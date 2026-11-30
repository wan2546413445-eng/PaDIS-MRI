"""Validate biased-padding equivalence, GR blocks, Adam/EMA and deployment reload."""
import argparse
import copy
import gc
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from check_lsc import differences, observations
from training.networks import GradientStructureConv, Patch_EDMPrecond, UNetBlock
from training.patch_loss_simplified_agg import SimplifiedAggPatchEDMLoss


def kernel_check(device, dtype):
    m = GradientStructureConv(3, 7).to(device=device, dtype=dtype)
    with torch.no_grad():
        for b in m.branches.values():
            b.scale.normal_()
            b.bias.normal_()
    x = torch.randn(2, 3, 13, 11, device=device, dtype=dtype, requires_grad=True)
    ref = F.conv2d(x, m.weight, m.bias, padding=1)
    masks = ([1,0,-1,2,0,-2,1,0,-1], [1,2,1,0,0,0,-1,-2,-1], [0,1,0,1,-4,1,0,1,0])
    for b, mask in zip(m.branches.values(), masks):
        offset = torch.randn_like(b.bias)
        mid = F.conv2d(x, b.mapping, offset)
        # Pad the complete intermediate border with the original pointwise bias.
        h = F.pad(mid, (1,1,1,1))
        outside = F.pad(torch.zeros_like(mid[:, :1]), (1,1,1,1), value=1)
        h = h + outside * offset.reshape(1,-1,1,1)
        ref = ref + F.conv2d(h, b.scale * x.new_tensor(mask).reshape(1,1,3,3), b.bias, groups=7)
    y = m(x)
    probe = torch.randn_like(y)
    vars_ = (x, *m.parameters())
    g = torch.autograd.grad(y, vars_, probe)
    r = torch.autograd.grad(ref, vars_, probe)
    atol = 1e-10 if dtype == torch.float64 else 3e-4
    for a, b in zip((y,*g), (ref,*r)):
        torch.testing.assert_close(a,b,atol=atol,rtol=atol)
    edge = torch.ones_like(y, dtype=torch.bool)
    edge[...,1:-1,1:-1] = False
    print(dtype, 'output max', (y-ref).abs().max().item(), 'border max',
          (y-ref)[edge].abs().max().item(), 'gradient max',
          max((a-b).abs().max().item() for a,b in zip(g,r)), flush=True)


def block_check(device):
    for adaptive in (True, False):
        m = UNetBlock(8, 16, 12, lsc_gr=True, adaptive_scale=adaptive,
                      init_zero=dict(init_weight=1)).to(device).eval()
        x = torch.randn(2,8,12,12, device=device)
        emb = torch.randn(2,12,device=device)
        skip_calls = []
        hook = m.skip.register_forward_hook(lambda mod, inp, out: skip_calls.append(out))
        actual = m(x,emb)
        hook.remove()
        assert len(skip_calls) == 1
        shortcut = skip_calls[0]
        h = m.conv0(F.silu(m.norm0(x)))
        params = m.affine(emb)[:,:,None,None]
        if adaptive:
            scale, shift = params.chunk(2,dim=1)
            u = F.silu(torch.addcmul(shift,m.norm1(h),scale+1))
        else:
            u = F.silu(m.norm1(h+params))
        torch.testing.assert_close(actual, (m.conv1(u+shortcut)+shortcut)*m.skip_scale)


def read_ema(path):
    with open(path, 'rb') as f:
        return pickle.load(f)['ema']


def compare(snapshot, deployed, device):
    x = torch.randn(2,2,32,32,device=device,requires_grad=True)
    pos = torch.randn_like(x)
    sig = x.new_tensor([.1,.75])
    def measure(path, fused):
        m = read_ema(path).eval().requires_grad_(False).to(device)
        assert sum(getattr(l,'inner_residual',False) for l in m.modules()) == 27
        assert sum(hasattr(l,'effective_parameters') for l in m.modules()) == (0 if fused else 27)
        return observations(m,x,pos,sig)
    for name,a,b in zip(('SongUNet','EDM','input gradient','PFS likelihood gradient'),
                         measure(snapshot,False),measure(deployed,True)):
        differences(name,a,b)


def full_check(device):
    model = Patch_EDMPrecond(img_resolution=512,img_channels=4,out_channels=2,model_type='SongUNet',
                             model_channels=128,channel_mult=[2,2,2],dropout=.05,lsc_gr=True).to(device)
    expected = {f'model.{part}.{size}x{size}_block{i}' for size in (512,256,128)
                for part,count in [('enc',4),('dec',5)] for i in range(count)}
    actual = {name for name,m in model.named_modules() if getattr(m,'inner_residual',False)}
    assert actual == expected
    for name in sorted(actual):
        m = model.get_submodule(name)
        assert isinstance(m.conv0,GradientStructureConv) and len(m.conv0.branches) == 3
        print(name, m.conv0.in_channels, m.conv0.out_channels)
    assert sum(p.numel() for p in model.parameters()) == 62515586
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = SimplifiedAggPatchEDMLoss(agg_rho=0,agg_gamma=0)
    before = {k:p.detach().clone() for k,p in model.named_parameters() if '.branches.' in k}
    for size in (16,32,64):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model,torch.randn(4,2,size+16,size+16,device=device),size,512)
        assert torch.isfinite(loss).all() and loss.shape == (4,2,size,size)
        loss.mean().backward()
        for key,p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), key
            if key in before:
                assert p.grad.abs().max() > 0, key
        optimizer.step()
        with torch.no_grad():
            for a,b in zip(ema.parameters(),model.parameters()):
                a.lerp_(b, .5)
        print('Adam + test EMA passed',size,flush=True)
    for k,v in before.items():
        assert not torch.equal(v,model.get_parameter(k)) and not torch.equal(v,ema.get_parameter(k)), k
    del model, optimizer, loss, before
    gc.collect()
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = [Path(tmp)/n for n in ('ema.pkl','ema-fused.pkl')]
        with src.open('wb') as f:
            pickle.dump({'ema':ema.cpu()},f)
        del ema
        subprocess.run([sys.executable,str(Path(__file__).with_name('fuse_lsc_gr.py')),str(src),str(dst)],check=True)
        subprocess.run([sys.executable,__file__,'--device',device,'--compare',str(src),str(dst)],check=True)
        assert sum(p.numel() for p in read_ema(dst).parameters()) == 54413186


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--compare',nargs=2)
    args = parser.parse_args()
    torch.manual_seed(123)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.compare:
        compare(*args.compare,args.device)
    else:
        for dtype in (torch.float64,torch.float32):
            kernel_check(args.device,dtype)
        block_check(args.device)
        full_check(args.device)
