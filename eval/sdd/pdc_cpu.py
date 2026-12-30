"""Small synthetic CPU checks, no optimization or MRI reconstruction."""
import argparse
import torch
from check import build, read
from tools.fuse_lsc import fuse
from training.patch_overlap_independent_loss import IndependentNoiseOverlapPatch_EDMLoss


def legacy(path):
    old = read(path)
    new = build(False).eval().requires_grad_(False)
    new.load_state_dict(old.state_dict(), strict=True)
    x = torch.randn(1, 2, 16, 16, requires_grad=True)
    pos = torch.randn_like(x)
    ys = [n(x, torch.tensor([.3]), pos) for n in (old, new, fuse(old))]
    gs = [torch.autograd.grad(y.sum(), x)[0] for y in ys]
    for values in (ys, gs):
        for v in values[1:]:
            torch.testing.assert_close(values[0], v, rtol=1e-5, atol=1e-6)
    print('PASS old BSS-LSC EMA, strict keys, P16 old/default/fused output & VJP')


def pdc(path):
    torch.manual_seed(123)
    net = read(path)
    assert net.model.sdd
    loss_fn = IndependentNoiseOverlapPatch_EDMLoss(
        lambda_overlap=1.25, active_patch_size=64, noise_mode='independent',
        alignment_mode='symmetric', pair_geometry='identical',
        spatial_weight_mode='uniform', consistency_weight='uniform')
    for side in (16, 32, 64):
        x = torch.randn(1, 2, 512, 512, requires_grad=True)
        seen = []
        def inspect(module, args, kw):
            z, sigma = args
            seen.append(z.size(0))
            if side == 64:
                assert torch.equal(sigma[0], sigma[1])
                assert torch.equal(kw['x_pos'][0], kw['x_pos'][1])
                assert not torch.equal(z[0], z[1])
        handle = net.register_forward_pre_hook(inspect, with_kwargs=True)
        loss = loss_fn(net, x, side, 512, torch.empty(1, 0))
        handle.remove()
        g = torch.autograd.grad(loss.mean(), x)[0]
        assert seen == ([2] if side == 64 else [1])
        assert torch.isfinite(g).all() and g.norm() > 0
        print('PASS P%d views=%s loss=%s input_grad=%g' % (side, seen, loss.shape, g.norm()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('sdd')
    ap.add_argument('--legacy', help='Original unfused C128 BSS-LSC snapshot')
    args = ap.parse_args()
    if args.legacy:
        legacy(args.legacy)
    pdc(args.sdd)
