"""Synthetic regression tests. Run from repository root. Only load trusted snapshots."""
import argparse
import ast
import copy
import os
import pickle
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as fn
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'train/padis-mri'), str(ROOT)]
from training.networks import Patch_EDMPrecond
from training.patch_overlap_independent_loss import IndependentNoiseOverlapPatch_EDMLoss
from tools.fuse_lsc import fuse


def check(tag, a, b):
    delta = (a-b).abs().max().item()
    print(tag, 'max_abs', delta, 'relative_inf', delta/max(b.abs().max().item(), 1e-12))
    torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)


def layers(net):
    return [m for m in net.modules() if hasattr(m, 'ms_out')]


def equivalence(net, old):
    state = old.state_dict()
    if not any(k.endswith('coefficients.sdc') for k in state):
        raise ValueError('Fused weights cannot recover SDC. Supply an unfused Balanced LSC EMA.')
    missing, extra = net.load_state_dict(state, strict=False)
    expected = {k for k in net.state_dict() if '.conv0.ms_' in k}
    print('unexpected', extra, 'missing', *missing, sep='\n')
    assert not extra and set(missing) == expected and len(missing) == 24
    assert len(layers(net)) == 4 and not layers(old)
    paths = [k for k,m in net.named_modules() if hasattr(m, 'ms_out')]
    for size in (16,32,64):
        x = torch.randn(1,2,size,size,device=device)
        pos = torch.randn_like(x)
        for level in (.01,.1,.3):
            sigma = torch.tensor([level],device=device)
            def evaluate(model):
                out = []
                hooks = [model.get_submodule(k).register_forward_hook(
                    lambda m, args, y: out.append(y.clone())) for k in paths]
                with torch.no_grad():
                    y = model(x,sigma,x_pos=pos)
                for hook in hooks:
                    hook.remove()
                assert len(out)==4
                return y,torch.cat([t.flatten() for t in out])
            a,b = evaluate(old)
            u,v = evaluate(net)
            check((size,level,'conv0'),v,b)
            check((size,level,'net'),u,a)


def reference(layer):
    m = copy.deepcopy(layer)
    with torch.no_grad():
        for p in m.coefficients.values():
            p.normal_(0,.002)
        m.ms_out.weight.normal_(0,.08)
        m.ms_out.bias.fill_(.2)
        m.bias.fill_(.13)
    x = torch.randn(2,m.in_channels,13,13,device=device,requires_grad=True)
    e = torch.randn(2,m.ms_noise.in_features,device=device)
    k = m.difference_kernel('sdc')
    print('kernel zero sum max',k.sum((2,3)).abs().max().item())
    assert k.sum((2,3)).abs().max()<1e-6
    def response(u,r):
        return fn.conv2d(u,k,padding=r,dilation=r)
    for r in (1,2):
        inp = torch.zeros_like(x)
        inp[0,0,6,6] = 1
        expected = torch.zeros_like(inp[0,0])
        expected[6-r:7+r:r,6-r:7+r:r] = k[0,0].flip((0,1))
        check(('impulse',r),response(inp,r)[0,0],expected)
        inp[0,0].fill_(1)
        c = response(inp,r)[0,0]
        print('constant',r,'interior max',c[r:-r,r:-r].abs().max().item(),'corner',c[0,0].item())
        assert c[r:-r,r:-r].abs().max()<1e-6
        check('corner',c[0,0],k[0,0,1:,1:].sum())
    h = m.ms_feature(x)+m.ms_noise(e)[:,:,None,None]
    g = .5*m.ms_out(fn.silu(h)).tanh()
    assert g.shape==(2,1,13,13)
    a,b = response(x,1),response(x,2)
    ref = (fn.conv2d(x,m.weight,m.bias,padding=1)
           +fn.conv2d(x,m.difference_kernel('fdc'),padding=1)+(1-g)*a+g*b)
    y = m(x,e)
    check('active formula',y,ref)
    grad = lambda out: torch.autograd.grad(out.square().mean(),x,retain_graph=True)[0]
    check('active input VJP',grad(y),grad(ref))
    contribution = torch.autograd.grad(g,x,(b-a).detach().sum(1,keepdim=True))[0].norm().item()
    print('gate path input gradient norm',contribution)
    assert contribution>0 and (g*(b-a)).abs().max()>1e-5


def dps(net):
    # Run the repo's actual inner step without importing BART, datasets or plotting.
    def tree(name):
        return ast.parse((ROOT/'eval'/name).read_text())
    nodes = [f for f in tree('denoise_padding.py').body if isinstance(f,ast.FunctionDef)
             and f.name in ('denoisedFromPatches','getIndices')]
    method = next(f for f in tree('recon.py').body if getattr(f,'name','')=='dps2')
    inner = next(t for t in ast.walk(method) if isinstance(t,ast.For)
                 and ast.unparse(t.iter)=='range(inner_loops)')
    class FFT:
        def forward(self,x):
            return torch.fft.fft2(torch.complex(x[:,0],x[:,1]),norm='ortho')[:,:,::2]
    x = torch.randn(1,1,32,32,dtype=torch.complex64,device=device)
    t = torch.tensor(.1,device=device)
    scope = dict(globals(),net=net,x=x,t_cur=t,alpha=.5*t*t,i=0,num_steps=1,verbose=False,
                 inner_loops=1,randn_like=torch.randn_like,zeta=3.,inverseop=FFT(),
                 latents_pos=torch.randn(1,2,32,32,device=device),w=32,psize=16,pad=0,
                 spaced=[0,16],patches=2,measurement=torch.randn(1,32,16,dtype=torch.complex64,device=device))
    exec(compile(ast.Module(nodes+[inner],[]),'dps_smoke','exec'),scope)
    v = scope['likelihood_grad'].norm().item()
    print('dps2 synthetic FFT grad norm',v,'update norm',(scope['x']-x).norm().item())
    assert v>0 and torch.isfinite(scope['x']).all() and not torch.equal(scope['x'],x)


def main(args):
    torch.set_num_threads(4)
    torch.manual_seed(123)
    random.seed(123)
    np.random.seed(123)
    print(torch.__version__,device,'C',args.width,'atol=rtol=2e-5')
    kw = dict(img_resolution=384,img_channels=4,out_channels=2,model_type='SongUNet',
              model_channels=args.width,channel_mult=[2,2,2],dropout=.05,lsc_branches=3,
              balanced_lsc=True,lsc_scale_shift=True,resample_filter=[1,1])
    if args.ema:
        with open(args.ema,'rb') as f:
            old = pickle.load(f)['ema'].to(device).eval()
        if not any(k.endswith('coefficients.sdc') for k in old.state_dict()):
            raise ValueError('Static fused EMA has no separate SDC. Use unfused BSS EMA.')
        kw = dict(old.init_kwargs)
        assert kw.get('balanced_lsc') and not kw.get('ms_ncdc')
        old_args = old.init_args
    else:
        old_args = ()
        old = Patch_EDMPrecond(**kw).to(device).eval()
        with torch.no_grad():
            for name,p in old.named_parameters():
                if 'coefficients.' in name:
                    p.normal_(0,.001)
    net = Patch_EDMPrecond(*old_args,**kw,ms_ncdc=True).to(device).eval()
    print('additional params',sum(p.numel() for p in net.parameters())-sum(p.numel() for p in old.parameters()))
    equivalence(net,old)
    del old
    try:
        fuse(net)
    except ValueError as exc:
        assert 'Dynamic' in str(exc)
        print(exc)
    else:
        raise AssertionError('fusion allowed')
    reference(layers(net)[0])
    if args.ema:
        return
    del net
    train(kw)


def train(kw):
    net = Patch_EDMPrecond(**kw,ms_ncdc=True).to(device).train()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    loss = IndependentNoiseOverlapPatch_EDMLoss(lambda_overlap=1.25,
             noise_mode='independent',alignment_mode='symmetric',
             pair_geometry='identical',spatial_weight_mode='uniform')
    opt = torch.optim.Adam(net.parameters(),lr=1e-4,foreach=False)
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    for i in range(4):
        start=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        sample = torch.randn(1,2,128,128,device=device)*.2
        calls=[]
        hook=net.register_forward_pre_hook(lambda mod,a: calls.append(a[0].shape[0]))
        value=loss(net,sample,64,128)
        hook.remove()
        assert calls==[2] and torch.isfinite(value).all()
        value.sum().backward()
        print('P64 step',i+1,'mean',value.detach().mean().item(),'grad norms: SDC out feature noise')
        for j,m in enumerate(layers(net)):
            norms=[p.grad.norm().item() for p in
                   (m.coefficients['sdc'],m.ms_out.weight,m.ms_feature.weight,m.ms_noise.weight)]
            print('block',j,*norms)
            assert np.isfinite(norms).all()
            if i==3:
                assert min(norms)>0
        opt.step()
        with torch.no_grad():
            for a,b in zip(ema.parameters(),net.parameters()):
                a.lerp_(b,.5)
        if device=='cuda':
            torch.cuda.synchronize()
            print('elapsed s',time.perf_counter()-start,'peak MiB',torch.cuda.max_memory_allocated()/2**20)
    del opt,net,value
    with tempfile.TemporaryFile() as f:
        pickle.dump({'ema':ema.cpu()},f)
        f.seek(0)
        restored=pickle.load(f)['ema'].eval()
    a=torch.randn(1,2,16,16)
    pos=torch.randn_like(a)
    with torch.no_grad():
        for model in [ema,restored]:
            assert len(layers(model))==4
        check('EMA reload',ema(a,torch.tensor(.1),pos),restored(a,torch.tensor(.1),pos))
    dps(restored.to(device))
    print('PASS')



if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    parser.add_argument('--width',type=int,default=128)
    parser.add_argument('--ema')
    args=parser.parse_args()
    device=args.device
    main(args)
