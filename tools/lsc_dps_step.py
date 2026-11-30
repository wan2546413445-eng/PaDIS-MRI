"""Measure the first original DPS update on a real validation slice."""
import argparse
import gc
import os
import pickle
from time import perf_counter
from unittest.mock import patch

import torch
import recon
from evaluator_fixed_seed123 import DPSHyperEvaluator


def run(snapshot, args):
    with open(snapshot, 'rb') as f:
        net = pickle.load(f)['ema'].eval().requires_grad_(False).cuda()
    evaluator = DPSHyperEvaluator(model=net, mask_select=args.mask, val_dir=args.val_dir,
                                 image_size=384, pad=64, psize=64, seed=123, sample_indices=[26])
    measurement, clean, operator = evaluator._load_sample(26)
    original_schedule = recon._ve_base_schedule
    original_grad = torch.autograd.grad
    gradient = []

    def first_interval(net, num_sigmas, sigma_min, sigma_max, rho, device):
        return original_schedule(net, args.steps, .003, 1., 7., device)[:2]

    def capture(*a, **kw):
        result = original_grad(*a, **kw)
        gradient.append(result[0].detach().cpu())
        return result

    with patch.object(recon, '_ve_base_schedule', first_interval):
        for i in range(4):
            evaluator._set_sample_seed(idx=26, gpu_id=0)
            evaluator._reset_sample_latent(gpu_id=0)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            with patch.object(torch.autograd, 'grad', capture if i == 3 else original_grad):
                out = evaluator.dps2_wrapper(inverse_op=operator, measurement=measurement, clean=clean,
                                            zeta=3., pad=64, psize=64, num_steps=args.steps, inner_loops=1)[0]
            torch.cuda.synchronize()
            if i in (1, 2):
                print(snapshot, 'first_update_s', perf_counter()-start,
                      'allocated_GiB', torch.cuda.max_memory_allocated()/2**30,
                      'reserved_GiB', torch.cuda.max_memory_reserved()/2**30)
    assert len(gradient) == 1
    return torch.as_tensor(out).cpu(), gradient[0]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot')
    p.add_argument('--compare', help='Optional second snapshot for numerical comparison')
    p.add_argument('--steps', type=int, default=40)
    p.add_argument('--mask', type=int, default=4)
    p.add_argument('--val-dir', default=os.getenv('VAL_DIR', '/mnt/SSD2/wsy/brain_multicoil/fastmri_3T_eval/val_t1-flair_subsamp/32dB'))
    args = p.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    first = run(args.snapshot, args)
    if args.compare:
        gc.collect()
        torch.cuda.empty_cache()
        second = run(args.compare, args)
        for name, a, b in zip(('first_update', 'likelihood_gradient'), first, second):
            d = (a-b).abs()
            print(name, 'max_abs_diff', d.max().item(), 'mean_abs_diff', d.mean().item(),
                  'relative_error', (d.norm()/a.norm().clamp_min(1e-30)).item())
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
