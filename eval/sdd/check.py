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
        options['sdd'] = True
    return Patch_EDMPrecond(**options)


def read(path):
    with open(path, 'rb') as stream:
        return pickle.load(stream)['ema'].cpu().eval().requires_grad_(False)


def save(net, path, deployed):
    with path.open('xb') as f:
        pickle.dump(dict(ema=net, lsc_deployment_only=deployed, sdd_random_probe=True), f)


def structure(net, sdd, deployed):
    m = net.model
    assert getattr(m, 'sdd', False) == sdd and not net.use_fp16
    blocks = [v for stack in (m.enc, m.dec) for k, v in stack.items() if '_block' in k]
    assert len(blocks) == 27
    assert sum(hasattr(v, 'coefficients') for v in m.modules()) == (0 if deployed else 27)
    for b in blocks:
        assert b.adaptive_scale and b.affine.weight.shape[0] == 512
        assert b.norm1.num_groups == 32 and b.conv1.out_channels == 256
        assert hasattr(b.conv0, 'coefficients') == (not deployed)
        assert not hasattr(b.conv0, 'ms_out')
        if not deployed:
            assert b.conv0.balanced_lsc and set(b.conv0.coefficients) == {'fdc', 'sdc'}
        else:
            assert not hasattr(b.conv0, 'effective_weight')
    high = blocks[-5:]
    for i, b in enumerate(high):
        width = ([512, 512, 256, 384, 256] if sdd else [512]*4+[384])[i]
        assert b.conv0.weight.shape == (256, width, 3, 3)
        assert b.norm0.num_groups == (24 if sdd and i == 3 else 32)
        assert (b.skip is None) == (sdd and i != 0)
        assert getattr(b, 'sdd_direct', False) == (sdd and i in (1, 3))
        if b.skip is not None:
            assert b.skip.weight.shape == (256, width, 1, 1)
        if sdd and i in (1, 3):
            w = b.conv0.weight if deployed else b.conv0.effective_weight()
            err = w[:, 256:].sum((-1, -2)).abs().max().item()
            assert err < 1e-6, err
            if not deployed:
                raw = b.conv0.weight + b.conv0.difference_kernel('fdc') + b.conv0.difference_kernel('sdc')
                assert torch.equal(raw[:, :256], w[:, :256])
                torch.testing.assert_close(raw[:, 256:] - raw[:, 256:].mean((-2,-1), True),
                                           w[:, 256:], rtol=0, atol=0)
            print('B%d skip kernel max |sum| %.3g' % (i, err))
    return high


def probe(net, sdd, deployed):
    high = structure(net, sdd, deployed)
    rng = torch.Generator().manual_seed(42)
    results = []
    for side, sigma in [(16, 1.), (32, .1), (64, .003)]:
        sources, visited, handles = [], [], []
        route = [4, 3, None, 0, None] if sdd else [4, 3, 2, 1, 0]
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


def gradient_check(net):
    for b in structure(net, True, False)[1:4:2]:
        b.requires_grad_(True)
        u = torch.randn(1, 256, 16, 16, requires_grad=True)
        s = torch.randn(1, b.in_channels-256, 16, 16, requires_grad=True)
        out = b(torch.cat((u, s), 1), torch.randn(1, 512), u)
        gs = torch.autograd.grad(out, (u, s, b.conv0.weight, *b.conv0.coefficients.values()),
                                 torch.randn_like(out))
        for g in gs:
            assert torch.isfinite(g).all() and g[:, :256].norm() > 0
            if g.shape[1] > 256:
                assert g[:, 256:].norm() > 0
        assert gs[2][:, 256:].mean((-2, -1)).abs().max() < 1e-6
        print('input gradient norms U/S', float(gs[0].norm()), float(gs[1].norm()))
        b.requires_grad_(False)


def compare(src, dst, sdd):
    a, b = read(src), read(dst)
    plain = fuse(a)
    restored = b.state_dict()
    assert plain.state_dict().keys() == restored.keys()
    for name, tensor in plain.state_dict().items():
        assert torch.equal(tensor, restored[name]), name
    plain.load_state_dict(restored, strict=True)
    del plain, restored
    if sdd:
        gradient_check(a)
    first, second = probe(a, sdd, False), probe(b, sdd, True)
    for side, pair, ref in zip((16, 32, 64), first, second):
        for what, x, y in zip(('output', 'input_VJP'), pair, ref):
            ok = torch.allclose(x, y, atol=1e-6, rtol=1e-5)
            print(side, what, 'max_abs', (x-y).abs().max().item(), 'allclose', ok)
            assert ok
    return [sum(p.numel() for p in net.parameters()) for net in (a, b)]


def generate(root, sdd):
    tag = 'sdd' if sdd else 'base'
    src, dst = root/(tag+'.pkl'), root/(tag+'-fused.pkl')
    net = build(sdd).eval().requires_grad_(False)
    save(net, src, False)
    del net
    save(fuse(read(src)), dst, True)
    return compare(src, dst, sdd)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('prepare').add_argument('directory', type=Path)
    verify = sub.add_parser('verify')
    verify.add_argument('variant', choices=['base', 'sdd'])
    verify.add_argument('src')
    verify.add_argument('dst')
    args = parser.parse_args()
    print('CPU', torch.__version__, 'atol=1e-6 rtol=1e-5')
    if args.action == 'prepare':
        args.directory.mkdir(parents=True, exist_ok=False)
        base = generate(args.directory, False)
        sdd = generate(args.directory, True)
        print('train/deploy params', base, sdd)
        assert [x-y for x,y in zip(base,sdd)] == [2721792,1673216]
    else:
        compare(args.src, args.dst, args.variant == 'sdd')
    print('PASS')
