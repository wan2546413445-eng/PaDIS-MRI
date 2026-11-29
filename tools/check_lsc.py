"""CPU/CUDA kernel, whole-network, EDM and likelihood-gradient checks."""
import argparse
import gc
import pickle
import time

import torch
import torch.nn.functional as F
from fuse_lsc import fuse
from training.networks import LocalStructureConv, Patch_EDMPrecond
from training.patch_loss_simplified_agg import SimplifiedAggPatchEDMLoss


def kernel_test(device):
    m = LocalStructureConv(3, 7, 5).double().to(device)
    with torch.no_grad():
        for p in m.coefficients.values():
            p.normal_()
    x = torch.randn(2, 3, 13, 11, device=device, dtype=torch.double, requires_grad=True)
    y = m(x)
    reference = F.conv2d(x, m.weight, m.bias, padding=1)
    for name, coeff in m.coefficients.items():
        w = m.difference_kernel(name)
        torch.testing.assert_close(w.sum((-1, -2)), torch.zeros_like(w[..., 0, 0]))
        if name in ('fdc', 'sdc'):
            torch.testing.assert_close(w.flip((-2, -1)), -w if name == 'fdc' else w)
        else:
            raw = torch.cat((coeff[..., :4], torch.randn_like(coeff[..., :1]), coeff[..., 4:]), -1)
            if name == 'adc':
                expected = raw - raw[..., [3, 0, 1, 6, 4, 2, 7, 8, 5]]
            else:
                expected = raw.clone()
                expected[..., 4] -= raw.sum(-1)
            torch.testing.assert_close(w.flatten(-2), expected)
        if name == 'sdc':
            ramp = torch.arange(143, device=device, dtype=x.dtype).reshape(1, 1, 13, 11)
            for field in (torch.ones_like(ramp), ramp):
                response = F.conv2d(field.expand(1, 3, 13, 11), w)
                torch.testing.assert_close(response, torch.zeros_like(response), atol=1e-10, rtol=0)
        reference = reference + F.conv2d(x, w, padding=1)
    torch.testing.assert_close(y, reference)
    probe = torch.randn_like(y)
    variables = (x, *m.parameters())
    for a, b in zip(torch.autograd.grad(y, variables, probe), torch.autograd.grad(reference, variables, probe)):
        torch.testing.assert_close(a, b)
        assert a.abs().max() > 0


def kernel_test_de(device):
    torch.manual_seed(123)
    m = LocalStructureConv(3, 7, 6).double().to(device)
    assert list(m.coefficients) == ['cdc', 'hdc', 'vdc', 'adc']
    with torch.no_grad():
        for p in m.coefficients.values():
            assert torch.count_nonzero(p) == 0
            p.normal_()
    x = torch.randn(2, 3, 13, 11, device=device, dtype=torch.double, requires_grad=True)
    ref = F.conv2d(x, m.weight, m.bias, padding=1)
    for name, p in m.coefficients.items():
        if name in ('hdc', 'vdc'):
            expected = p.new_zeros((*p.shape[:-1], 9))
            pos, neg = ([0, 3, 6], [2, 5, 8]) if name == 'hdc' else ([0, 1, 2], [6, 7, 8])
            expected[..., pos] = p
            expected[..., neg] = -p
        else:
            raw = torch.cat((p[..., :4], torch.randn_like(p[..., :1]), p[..., 4:]), -1)
            if name == 'cdc':
                expected = raw.clone()
                expected[..., 4] -= raw.sum(-1)
            else:
                expected = raw - raw[..., [3, 0, 1, 6, 4, 2, 7, 8, 5]]
        expected = expected.reshape_as(m.weight)
        actual = m.difference_kernel(name)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual.sum((-1, -2)), torch.zeros_like(actual[..., 0, 0]))
        ref = ref + F.conv2d(x, expected, padding=1)
    y = m(x)
    torch.testing.assert_close(y, ref)
    variables = (x, *m.parameters())
    probe = torch.randn_like(y)
    for a, b in zip(torch.autograd.grad(y, variables, probe), torch.autograd.grad(ref, variables, probe)):
        torch.testing.assert_close(a, b)
        assert a.abs().max() > 0
    print('LSC-DE: official kernel transforms, output and gradients passed', flush=True)


def model(variant):
    torch.manual_seed(123)
    return Patch_EDMPrecond(img_resolution=512, img_channels=4, out_channels=2,
                            model_type='SongUNet', model_channels=128,
                            channel_mult=[2, 2, 2], dropout=.05, lsc_branches=variant)


def differences(label, a, b):
    err = (a-b).abs()
    print(label, 'max_abs_diff', err.max().item(), 'mean_abs_diff', err.mean().item(),
          'relative_error', (err.norm()/a.norm().clamp_min(1e-30)).item(), flush=True)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


def observations(net, x, pos, sigma):
    raw = []
    hook = net.model.register_forward_hook(lambda m, args, out: raw.append(out.detach()))
    try:
        y = net(x, sigma, x_pos=pos)
    finally:
        hook.remove()
    grad = torch.autograd.grad(y.sum(), x, retain_graph=True)[0]
    # Deterministic multi-coil PFS test operator and complex k-space residual.
    c = torch.complex(y[:, 0], y[:, 1])[:, None]
    sens = torch.stack((1 + .1*pos[:, 0], .5j + .1*pos[:, 1]), dim=1)
    measured = torch.fft.fft2(c*sens, norm='ortho')[..., ::4]
    sse = (measured - (.2 + .4j)).abs().square().sum()
    likelihood = torch.autograd.grad(sse, x)[0]
    return raw[0], y.detach(), grad, likelihood


def check_fusion(net, device):
    plain = fuse(net).to(device)
    net.eval().requires_grad_(False)
    x = torch.randn(1, 2, 32, 32, device=device, requires_grad=True)
    pos = torch.rand_like(x)*2-1
    sigma = x.new_tensor([.35])
    for label, a, b in zip(('SongUNet', 'EDM', 'input_gradient', 'PFS_SSE_gradient'),
                           observations(net, x, pos, sigma), observations(plain, x, pos, sigma)):
        differences(label, a, b)
    print('fused parameters', sum(p.numel() for p in plain.parameters()), flush=True)


def full_test(variant, device):
    base = model(0).eval()
    net = model(variant).eval()
    state = net.state_dict()
    if variant == 6:
        layers = [m for m in net.modules() if hasattr(m, 'difference_kernel')]
        assert len(layers) == 27
        assert all(list(m.coefficients) == ['cdc', 'hdc', 'vdc', 'adc'] for m in layers)
        assert sum(p.numel() for p in base.parameters()) == 54413186
        assert sum(p.numel() for p in net.parameters()) == 113526658
    for k, tensor in base.state_dict().items():
        assert torch.equal(tensor, state[k]), k
    for layer in net.modules():
        if hasattr(layer, 'effective_weight'):
            assert torch.equal(layer.weight, layer.effective_weight())
    x = torch.randn(4, 2, 16, 16, device=device)
    pos = torch.randn_like(x)
    sigma = torch.ones(4, device=device)
    with torch.no_grad():
        initial = base.to(device)(x, sigma, x_pos=pos)
        del base
        assert torch.equal(initial, net.to(device)(x, sigma, x_pos=pos))
    net.train()
    objective = SimplifiedAggPatchEDMLoss(agg_rho=0, agg_gamma=0)
    for side in (16, 32, 64):
        net.zero_grad(set_to_none=True)
        loss = objective(net, torch.randn(4, 2, side+8, side+8, device=device), side, 512)
        assert tuple(loss.shape) == (4, 2, side, side) and loss.isfinite().all()
        loss.mean().backward()
        for key, p in net.named_parameters():
            assert p.grad is not None and p.grad.isfinite().all(), key
            if '.coefficients.' in key:
                assert p.grad.abs().max() > 0, key
        print('passed full EDM backward', variant, side, flush=True)
    net.zero_grad(set_to_none=True)
    print('train parameters', variant, sum(p.numel() for p in net.parameters()), flush=True)
    if variant:
        with torch.no_grad():
            for key, p in net.named_parameters():
                if '.coefficients.' in key:
                    p.normal_(std=.002)
        check_fusion(net, device)


def benchmark(net, device, batch):
    net.eval().requires_grad_(False)
    x = torch.randn(batch, 2, 64, 64, device=device, requires_grad=True)
    pos = torch.rand_like(x)
    sigma = x.new_full((batch,), .3)
    for i in range(6):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        y = net(x, sigma, x_pos=pos)
        torch.cuda.synchronize()
        split = time.perf_counter()
        torch.autograd.grad(y, x, torch.ones_like(y))
        torch.cuda.synchronize()
        if i:
            print('batch', batch, 'forward_ms', 1000*(split-start), 'input_grad_ms',
                  1000*(time.perf_counter()-split), 'peak_GiB', torch.cuda.max_memory_allocated()/2**30)
        del y


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--variant', type=int, choices=[0, 3, 4, 5, 6])
    parser.add_argument('--snapshot')
    parser.add_argument('--benchmark-batch', type=int)
    args = parser.parse_args()
    torch.manual_seed(123)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    kernel_test(args.device)
    print('kernel tests passed', flush=True)
    if args.variant == 6:
        kernel_test_de(args.device)
    if args.variant is not None:
        full_test(args.variant, args.device)
    if args.snapshot:
        with open(args.snapshot, 'rb') as f:
            ema = pickle.load(f)['ema'].to(args.device)
        if args.benchmark_batch:
            benchmark(ema, args.device, args.benchmark_batch)
        else:
            check_fusion(ema, args.device)
