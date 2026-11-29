"""Check CGA placement, pairing, gradients, FP32 EMA equivalence and isolated reload."""
import argparse
import gc
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from check_lsc import differences, model, observations
from training.networks import ContentGuidedAttention, Patch_EDMPrecond
from training.patch_loss_simplified_agg import SimplifiedAggPatchEDMLoss


def split_pa(layer, x, coarse):
    # Test-only equivalent of the interleaved 2C -> C grouped convolution.
    def depthwise(image, kernel, bias):
        padded = F.pad(image, (3, 3, 3, 3), mode='reflect')
        return F.conv2d(padded, kernel, bias, groups=image.shape[1])
    w = layer.weight
    return (depthwise(x, w[:, :1], layer.bias) + depthwise(coarse, w[:, 1:], None)).sigmoid()


def paired_pa(layer, x, coarse):
    return layer(torch.stack((x, coarse), 2).flatten(1, 2)).sigmoid()


def pa_check(device):
    layer = ContentGuidedAttention(8).double().to(device).pa
    x, coarse = [torch.randn(2, 8, 11, 13, dtype=torch.float64, device=device, requires_grad=True)
                 for _ in range(2)]
    probe = torch.randn_like(x)
    args = (x, coarse, layer.weight, layer.bias)
    a, b = [fn(layer, x, coarse) for fn in (paired_pa, split_pa)]
    for u, v in zip((a, *torch.autograd.grad(a, args, probe)), (b, *torch.autograd.grad(b, args, probe))):
        torch.testing.assert_close(u, v, atol=1e-10, rtol=1e-9)
    print('FP64 PA output, feature/coarse and weight/bias gradients passed', flush=True)


def bench_pa():
    batch = int(os.environ.get('PADIS_PATCH_BATCH', 49))
    for name, fn in [('paired', paired_pa), ('split', split_pa)]:
        for mode in ('train', 'input_grad'):
            torch.cuda.empty_cache()
            layer = ContentGuidedAttention(256).cuda().pa.requires_grad_(mode == 'train')
            x, coarse = [torch.randn(batch, 256, 64, 64, device='cuda', requires_grad=True) for _ in range(2)]
            variables = (x, coarse, *layer.parameters()) if mode == 'train' else (x, coarse)
            durations, peaks = [], []
            for i in range(5):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                out = fn(layer, x, coarse)
                grads = torch.autograd.grad(out.sum(), variables)
                torch.cuda.synchronize()
                if i:
                    durations.append(time.perf_counter()-start)
                    peaks.append(torch.cuda.max_memory_allocated()/2**30)
                del out, grads
            print(name, mode, 'patch_batch', batch, 'peak_GiB', max(peaks),
                  'ms', 1000*sum(durations)/len(durations), flush=True)
            del layer, x, coarse, variables


def restored(folder, device):
    with (folder/'fused.pkl').open('rb') as f:
        net = pickle.load(f)['ema'].to(device)
    assert len([k for k,_ in net.named_modules() if k.endswith('.cga')]) == 2
    assert not any('coefficients.' in k for k in net.state_dict())
    assert sum(p.numel() for p in net.parameters()) == 54497416
    data = torch.load(folder/'probes.pt', map_location=device)
    vals = observations(net, data['x'].requires_grad_(), data['pos'], data['sigma'])
    for name, a, b in zip(('raw', 'EDM', 'input_grad', 'PFS_SSE_grad'), data['expected'], vals):
        differences(name, a, b)


def full(device):
    base = model(3)
    torch.manual_seed(123)
    net = Patch_EDMPrecond(**dict(base.init_kwargs, decoder_cga=True))
    state = net.state_dict()
    for k, t in base.state_dict().items():
        assert torch.equal(t, state[k]), k
    del base, state
    expected = ['model.dec.256x256_block4.cga', 'model.dec.512x512_block4.cga']
    modules = dict(net.named_modules())
    assert [k for k in modules if k.endswith('.cga')] == expected
    assert sum(hasattr(m, 'effective_weight') for m in modules.values()) == 27
    assert sum(p.numel() for p in net.parameters()) == 75993224
    del modules
    objective = SimplifiedAggPatchEDMLoss(agg_rho=0, agg_gamma=0)
    net.train().to(device)
    for side in (16, 32, 64):
        net.zero_grad(set_to_none=True)
        shapes = []
        hooks = [net.get_submodule(k).register_forward_hook(lambda m, a, out: shapes.append(tuple(out.shape)))
                 for k in expected]
        loss = objective(net, torch.randn(4, 2, side+8, side+8, device=device), side, 512)
        for h in hooks:
            h.remove()
        assert shapes == [(4, 256, side//2, side//2), (4, 256, side, side)]
        assert torch.isfinite(loss).all()
        loss.mean().backward()
        for k, p in net.named_parameters():
            if '.cga.' in k or '.coefficients.' in k:
                assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0, k
        print('EDM backward passed', shapes, flush=True)
    net.zero_grad(set_to_none=True)
    net.eval().requires_grad_(False)
    # Nonzero LSC coefficients exercise folding. Keep learned layer scales realistic.
    with torch.no_grad():
        for k, p in net.named_parameters():
            if '.coefficients.' in k:
                p.normal_(std=.002)
    x = torch.randn(2, 2, 32, 32, device=device, requires_grad=True)
    pos = torch.randn_like(x)
    sigma = x.new_tensor([.1, .75])
    values = observations(net, x, pos, sigma)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        torch.save(dict(x=x.detach().cpu(), pos=pos.cpu(), sigma=sigma.cpu(),
                        expected=[v.detach().cpu() for v in values]), folder/'probes.pt')
        with (folder/'ema.pkl').open('wb') as f:
            pickle.dump({'ema': net.cpu()}, f)
        del net, loss, values
        gc.collect()
        subprocess.run([sys.executable, str(Path(__file__).with_name('fuse_lsc.py')),
                        str(folder/'ema.pkl'), str(folder/'fused.pkl')], check=True)
        subprocess.run([sys.executable, __file__, '--device', device, '--reload', str(folder)], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    parser.add_argument('--pa-bench', action='store_true')
    parser.add_argument('--reload', type=Path)
    args = parser.parse_args()
    torch.manual_seed(123)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.reload:
        restored(args.reload, args.device)
    else:
        pa_check(args.device)
        if args.pa_bench:
            bench_pa()
        else:
            full(args.device)
