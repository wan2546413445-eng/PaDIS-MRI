"""CPU construction, strict serialization and functional acceptance."""
import argparse
import pickle
from pathlib import Path

import torch
from training.networks import Patch_EDMPrecond
from tools.fuse_lsc import fuse


def build(sdd):
    torch.manual_seed(123)
    options = dict(img_resolution=512, img_channels=4, out_channels=2, label_dim=0,
                   use_fp16=False, model_type='SongUNet', model_channels=128,
                   channel_mult=[2, 2, 2], embedding_type='positional', dropout=.05,
                   encoder_type='standard', decoder_type='standard', channel_mult_noise=1,
                   resample_filter=[1, 1], lsc_branches=3, balanced_lsc=True, lsc_scale_shift=True)
    if sdd:
        options.update(sdd_pair=True, pair_version=1, pair_deploy=False)
    return Patch_EDMPrecond(**options)


def read(path):
    with open(path, 'rb') as stream:
        return pickle.load(stream)['ema'].cpu().eval().requires_grad_(False)


def save(net, path, deployed):
    with path.open('xb') as f:
        pickle.dump(dict(ema=net, lsc_deployment_only=deployed, sdd_random_probe=True), f)



def structure(net, pair, deployed):
    m = net.model
    assert not net.use_fp16 and bool(getattr(m, 'sdd_pair', False)) == pair
    assert bool(getattr(m, 'sdd', False)) == pair
    blocks = [b for stack in (m.enc, m.dec) for k, b in stack.items() if '_block' in k]
    assert len(blocks) == 27
    high = blocks[-5:]
    if pair:
        assert m.pair_version == 1 and m.pair_deploy == deployed
        assert [b.in_channels for b in high] == [512, 512, 256, 384, 256]
        assert high[3].norm0.num_groups == 24 and high[3].norm1.num_groups == 32
        assert [b.skip is None for b in high] == [False, True, True, True, True]
        assert not getattr(high[1].conv0, 'sdd_project', False)
    for b in blocks:
        special = pair and not deployed and b is high[3]
        assert getattr(b, 'pair_train', False) == special
        assert b.adaptive_scale and b.affine.out_features == (384 if special else 512)
        assert b.conv1.in_channels == (192 if special else 256)
        assert b.norm1.weight.numel() == b.norm1.bias.numel() == b.conv1.in_channels
        if deployed:
            assert not hasattr(b.conv0, 'effective_weight') and not hasattr(b.conv0, 'kernels')
        elif not special:
            assert set(b.conv0.coefficients) == {'fdc','sdc'} and b.conv0.balanced_lsc
    return high


def probe(net, sdd, deployed):
    high = structure(net, sdd, deployed)
    rng = torch.Generator().manual_seed(42)
    results = []
    for side, sigma in [(16, 1.), (32, .1), (64, .003)]:
        sources, visited, handles = [], [], []
        route = [4, 2, None, 0, None] if sdd else [4, 3, 2, 1, 0]
        for b in list(net.model.enc.values())[:5]:
            handles.append(b.register_forward_hook(lambda m, args, y: sources.append(y)))
        def before(b, args):
            i = len(visited)
            assert b is high[i]
            j = route[i]
            z = args[0]
            assert z.shape == (1, b.in_channels, side, side)
            if j is not None:
                assert torch.equal(z[:, 256:], sources[j])
            if i:
                assert torch.equal(z[:, :256], visited[-1])
            if sdd and i in (1, 3):
                assert args[2] is visited[-1]
        for b in high:
            handles.append(b.register_forward_pre_hook(before))
            handles.append(b.register_forward_hook(lambda m, args, y: visited.append(y)))
        x = torch.randn(1, 2, side, side, generator=rng, requires_grad=True)
        pos = torch.rand(x.shape, generator=rng) * 2 - 1
        y = net(x, torch.tensor([sigma]), x_pos=pos)
        assert y.shape == x.shape and len(visited) == 5
        grad, = torch.autograd.grad(y, x, torch.randn(y.shape, generator=rng))
        assert torch.isfinite(grad).all() and grad.norm() > 0
        results.append((y.detach(), grad))
        for hook in handles:
            hook.remove()
        print('P%d actual routes' % side, route, 'verified')
    return results


def report(tag, x, y):
    delta = (x-y).abs()
    rel = (delta / y.abs().clamp_min(1e-12)).max().item()
    ok = torch.allclose(x, y, atol=1e-6, rtol=1e-5)
    print(tag, x.dtype, 'max_abs', delta.max().item(), 'max_rel', rel, 'allclose', ok,
          'outside', int((delta > 1e-6 + 1e-5*y.abs()).sum()))
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    return ok


def verify_pair(b, plain):
    from unittest.mock import patch
    import torch.nn.functional as F
    w, bias = b.conv0.kernels()
    pos, neg = w[128::2], w[129::2]
    wd = pos[:, 256:]
    err = wd.sum((-1,-2)).abs().max().item()
    assert err < 1e-6 and wd.flatten(2).norm(dim=2).min() > 0
    assert torch.equal(w, plain.conv0.weight) and torch.equal(bias, plain.conv0.bias)
    assert torch.equal(w[128::2, :256], w[129::2, :256])
    assert torch.equal(wd, -neg[:, 256:]) and torch.equal(bias[128::2], bias[129::2])
    assert w[:128, 256:].sum((-1,-2)).abs().max() > .001
    idx = torch.cat((torch.arange(128), torch.arange(128,192).repeat_interleave(2)))
    for attr in ('weight','bias'):
        assert torch.equal(getattr(b.norm1,attr)[idx], getattr(plain.norm1,attr))
        assert torch.equal(getattr(b.affine,attr)[torch.cat((idx, idx+192))], getattr(plain.affine,attr))
    v = plain.conv1.weight
    assert torch.equal(v[:,128::2], -v[:,129::2]) and torch.equal(v[:,128::2], b.conv1.weight[:,128:])
    assert torch.equal(plain.conv1.bias,b.conv1.bias)
    t = torch.randn(1,64,8,8)
    cancel = F.conv2d(t.repeat_interleave(2,1),v[:,128:],padding=1)
    print('Wd max|sum|', err, 'norm', wd.norm().item(), 'pair-only cancellation', cancel.abs().max().item())
    assert cancel.abs().max() < 1e-6
    b.requires_grad_(True).train()
    u, s = [torch.randn(1,n,9,9,requires_grad=True) for n in (256,128)]
    emb = torch.randn(1,512)
    seen = []
    original = F.dropout
    def capture(x, p, training):
        assert p == .05 and training
        seen.append(x.detach())
        return original(x,p,training)
    with patch.object(F,'dropout',capture):
        y = b(torch.cat((u,s),1), emb, u)
    with torch.no_grad():
        h = b.conv0(F.silu(b.norm0(torch.cat((u,s),1))))
        scale, shift = b.affine(emb).chunk(2,1)
        f = F.silu(torch.addcmul(shift[:,idx,None,None], b.norm1(h), 1+scale[:,idx,None,None]))
        assert len(seen) == 1 and torch.equal(seen[0], torch.cat([f[:,:128],f[:,128::2]-f[:,129::2]],1))
    grads = torch.autograd.grad(y, (u,s,*b.parameters()), torch.randn_like(y))
    assert all(torch.isfinite(g).all() and g.norm()>0 for g in grads)
    assert grads[2+list(dict(b.named_parameters())).index('conv1.weight')][:,128:].norm()>0
    print('gradient norms', dict(zip(['U','S0',*dict(b.named_parameters())],[g.norm().item() for g in grads])))
    b.eval().requires_grad_(False)


def local(b, plain, dtype):
    from copy import deepcopy
    b, plain = deepcopy(b).to(dtype), deepcopy(plain).to(dtype)
    if dtype == torch.float64:
        from tools.pair_fusion import expand_pair
        sd = plain.state_dict()
        sd.update(expand_pair(b))
        plain.load_state_dict(sd, strict=True)
    torch.manual_seed(382)
    u, s = [torch.randn(1,n,16,16,dtype=dtype,requires_grad=True) for n in (256,128)]
    emb = torch.randn(1,512,dtype=dtype)
    v = torch.randn_like(u)
    def run(block):
        out = block(torch.cat((u,s),1),emb,u)
        return (out,*torch.autograd.grad(out,(u,s),v))
    checks = [report('B3 '+key,x,y) for key,x,y in zip(['out','VJP_U','VJP_S0'],run(b),run(plain))]
    if dtype == torch.float64:
        assert all(checks)
    return all(checks)


@torch.no_grad()
def stress(net):
    torch.manual_seed(412)
    b = structure(net,True,False)[3]
    b.conv0.coords.normal_(0,.017)
    b.conv0.center_bias.normal_(0,.1)
    b.norm1.weight.uniform_(.6,1.4)
    b.norm1.bias.normal_(0,.1)
    b.affine.bias.normal_(0,.2)
    b.conv1.weight.normal_(0,.012)
    b.conv1.bias.normal_(0,.05)
    for p in b.conv0.free.coefficients.values():
        p.normal_(0,.004)
    list(net.model.dec.values())[-1].weight.normal_(0,.01)


def verify(src,dst):
    a, b = read(src), read(dst)
    ref = fuse(a)
    sd = b.state_dict()
    assert ref.state_dict().keys() == sd.keys()
    for k,t in ref.state_dict().items():
        assert torch.equal(t,sd[k]), k
    ref.load_state_dict(sd,strict=True)
    del ref,sd
    left,right = structure(a,True,False)[3],structure(b,True,True)[3]
    verify_pair(left,right)
    ok = local(left,right,torch.float32)
    local(left,right,torch.float64)
    x,y = probe(a,True,False),probe(b,True,True)
    for side,xx,yy in zip((16,32,64),x,y):
        for label,t,v in zip(('output','input_VJP'),xx,yy):
            ok &= report('P%d '%side+label,t,v)
    print('parameters',*[sum(p.numel() for p in n.parameters()) for n in (a,b)])
    return ok


if __name__ == '__main__':
    import sys
    print('CPU',torch.__version__, 'atol=1e-6 rtol=1e-5 relative floor 1e-12')
    if sys.argv[1] == 'verify':
        passed = verify(*sys.argv[2:])
    else:
        root = Path(sys.argv[1])
        root.mkdir(exist_ok=False,parents=True)
        passed = True
        for tag in ('pair','stress'):
            print('CASE', tag)
            src, dst = root/(tag+'.pkl'),root/(tag+'-fused.pkl')
            net = build(True).eval().requires_grad_(False)
            if tag == 'stress':
                stress(net)
            save(net,src,False)
            del net
            save(fuse(read(src)),dst,True)
            passed &= verify(src,dst)
    print('FP32 allclose:',passed)
    if not passed:
        sys.exit(2)
