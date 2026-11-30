"""Validate a serialized BSS-LSC EMA and its deployed EMA on identical probes."""
import argparse
import pickle
import torch


def probe(path, deployed):
    with open(path, 'rb') as stream:
        net = pickle.load(stream)['ema'].cpu().eval().requires_grad_(False)
    affine = {}
    for name, block in net.named_modules():
        if not hasattr(block, 'adaptive_scale'):
            continue
        ordinary = '_block' in name.rsplit('.', 1)[-1]
        assert block.adaptive_scale == ordinary, name
        if ordinary:
            assert block.affine.weight.shape[0] == 2 * block.out_channels
            assert getattr(block.conv0, 'balanced_lsc', False) == (not deployed)
            assert hasattr(block.conv0, 'coefficients') == (not deployed)
            affine[name] = (block.affine.weight.detach(), block.affine.bias.detach())
    assert len(affine) == 27
    rng = torch.Generator().manual_seed(123)
    results = []
    for side, noise in ((16, 1.), (32, .1), (64, .003)):
        x = torch.randn(1, 2, side, side, generator=rng, requires_grad=True)
        pos = torch.rand(x.shape, generator=rng) * 2 - 1
        y = net(x, torch.tensor([noise]), x_pos=pos)
        grad, = torch.autograd.grad(y, x, torch.randn(y.shape, generator=rng))
        results.append((y.detach(), grad))
    return affine, results


def verify(src, dst):
    a, expected = probe(src, False)
    b, actual = probe(dst, True)
    assert a.keys() == b.keys()
    for key in a:
        for x, y in zip(a[key], b[key]):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
    for side, pair, reference in zip((16, 32, 64), actual, expected):
        for name, x, y in zip(('EDM', 'input_grad'), pair, reference):
            torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-5)
            print(f'{side} {name} max_abs_diff={(x-y).abs().max().item():.6g}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source')
    p.add_argument('fused')
    args = p.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    verify(args.source, args.fused)
