"""Validate exact backends and input/parameter derivatives with learned nonzero bases."""
import argparse
import os
import pickle
from unittest.mock import patch
import torch
import torch.nn.functional as F
from training.networks import NoiseAdaptiveLocalStructureConv, Patch_EDMPrecond
from deploy_na_lsc import layers


def math_check(cin, cout, dtype, device):
    m = NoiseAdaptiveLocalStructureConv(cin, cout, 8).to(device=device, dtype=dtype)
    with torch.no_grad():
        for p in m.coefficients.values():
            p.normal_()
    x = torch.randn(4, cin, 9, 8, device=device, dtype=dtype, requires_grad=True)
    e = torch.randn(4, 8, device=device, dtype=dtype, requires_grad=True)
    ref = torch.cat([F.conv2d(x[i:i+1],m.conditioned_weight(c),m.bias,padding=1)
                     for i,c in enumerate(1+m.noise_affine(e))])
    grad = torch.randn_like(ref)
    inputs = (x,e,*m.parameters())
    expected = torch.autograd.grad(ref, inputs, grad)
    tol = dict(atol=2e-4,rtol=2e-4) if dtype==torch.float32 else dict(atol=1e-10,rtol=1e-10)
    for backend in ('response','grouped'):
        with patch.dict(os.environ,PADIS_NA_BACKEND=backend):
            out = m(x,e)
            torch.testing.assert_close(out,ref,**tol)
            for g,r in zip(torch.autograd.grad(out, inputs, grad),expected):
                torch.testing.assert_close(g,r,**tol)
            print(dtype,cin,cout,backend,'max_abs_output_error',float((out-ref).abs().max()))


def legacy_check(device):
    import hashlib
    from na_reference.networks_before_na import Patch_EDMPrecond as Before
    x = torch.linspace(-1,1,512,device=device).reshape(1,2,16,16)
    variants = [{}, *[{'lsc_branches':n} for n in (3,4,5,6)],
                {'lsc_branches':3,'decoder_cga':True}, {'lsc_gr':True},
                *[{'wdr_variant':v} for v in ('baseline','v0','v1','v2','v3','v4')]]
    def digest(constructor, config):
        torch.manual_seed(123)
        model = constructor(img_resolution=512,img_channels=4,out_channels=2,
                            model_type='SongUNet',model_channels=128,
                            channel_mult=[2,2,2],**config).eval()
        h = hashlib.sha256()
        for key, value in model.state_dict().items():
            h.update(key.encode())
            h.update(value.numpy().tobytes())
        with torch.no_grad():
            output = model.to(device)(x,torch.ones(1,device=device),torch.zeros_like(x))
        return h.hexdigest(),sum(p.numel() for p in model.parameters()),output.cpu()
    for cfg in variants:
        before = digest(Before,cfg)
        after = digest(Patch_EDMPrecond,cfg)
        assert before[:2] == after[:2] and torch.equal(before[2],after[2]),cfg
        print('legacy regression passed',cfg,after[:2])


def verify_pair(raw, deployed, device):
    with open(raw,'rb') as f:
        a = pickle.load(f)['ema'].eval().requires_grad_(False).to(device)
    with open(deployed,'rb') as f:
        b = pickle.load(f)['ema'].eval().requires_grad_(False).to(device)
    x = torch.randn(2,2,16,16,device=device,requires_grad=True)
    pos = torch.randn_like(x)
    for sig,builds in ((1.,27),(1.,27),(.003,54)):
        sigma = torch.full((2,),sig,device=device)
        y = a(x,sigma,pos)
        z = b(x,sigma,pos)
        torch.testing.assert_close(y,z,atol=1e-4,rtol=2e-4)
        grad = torch.randn_like(y)
        g,h = [torch.autograd.grad(v,x,grad)[0] for v in (y,z)]
        torch.testing.assert_close(g,h,atol=2e-4,rtol=3e-4)
        stats = b.na_cache_stats()
        assert stats['cache_build_count']==builds,stats
        print(stats)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda')
    p.add_argument('--compare',nargs=2)
    args=p.parse_args()
    torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if args.compare:
        verify_pair(*args.compare,args.device)
    else:
        legacy_check(args.device)
        for dtype in (torch.float64,torch.float32):
            for shape in ((2,3),(5,2)):
                math_check(*shape,dtype,args.device)
        net=Patch_EDMPrecond(model_type="SongUNet",img_resolution=512,img_channels=4,out_channels=2,model_channels=128,
                             channel_mult=[2,2,2],num_blocks=4,na_lsc=True)
        blocks=layers(net)
        assert len({id(m.noise_affine) for _,m in blocks})==27
        expected = {f'model.{stage}.{r}x{r}_block{i}.conv0' for r in (128,256,512)
                    for stage,n in [('enc',4),('dec',5)] for i in range(n)}
        assert {n for n,_ in blocks} == expected
        assert not any(getattr(m,'inner_residual',False) or hasattr(m,'cga') for m in net.modules())
        emb=net.model.noise_embedding(torch.tensor([1.,.003]).log()/4)
        for name,m in blocks:
            c=1+m.noise_affine(emb)
            assert not torch.equal(c[0],c[1])
            print(name,c.detach().tolist())
        count=sum(p.numel() for p in net.parameters())
        print('trainable parameters',count)
        assert count==75936696
