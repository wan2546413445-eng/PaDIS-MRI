"""Foreground single-GPU resource probes. No training checkpoints are written."""
import argparse
import copy
import hashlib
import json
import os
import random
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from check import read, structure


class Resident:
    """Sample this PID's NVML compute memory. Missing or inaccessible data stays null."""
    def __init__(self):
        self.stop = threading.Event()
        self.peak = None
        self.count = 0
        self.thread = None
        self.error = None
        try:
            import pynvml as nv
            nv.nvmlInit()
            self.nv = nv
            self.devices = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
            self.thread = threading.Thread(target=self.poll)
            self.thread.start()
        except Exception as e:
            self.error = str(e)

    def poll(self):
        try:
            while True:
                for device in self.devices:
                    for p in self.nv.nvmlDeviceGetComputeRunningProcesses(device):
                        if p.pid == os.getpid() and p.usedGpuMemory is not None and 0 < p.usedGpuMemory < 2**60:
                            self.peak = max(self.peak or 0, p.usedGpuMemory)
                            self.count += 1
                if self.stop.wait(.005):
                    return
        except Exception as e:
            self.error = str(e)

    def close(self):
        if self.thread:
            self.stop.set()
            self.thread.join()
            self.nv.nvmlShutdown()
        return dict(process_bytes=None if self.error else self.peak, nvml_samples=self.count,
                    nvml_error=self.error, method='NVML current PID polling, 5 ms wait')


def measure(fn):
    torch.cuda.synchronize()
    meter = Resident()
    meter.prior = (torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved())
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        result = fn()
        torch.cuda.synchronize()
        duration = time.perf_counter() - start
    finally:
        proc = meter.close()
    return dict(seconds=duration, prior_allocated=meter.prior[0], prior_reserved=meter.prior[1], allocated_bytes=torch.cuda.max_memory_allocated(),
                reserved_bytes=torch.cuda.max_memory_reserved(), **proc, **result)


def dps(args, net, report):
    import recon
    from evaluator_fixed_seed123 import DPSHyperEvaluator
    ev = DPSHyperEvaluator(model=net, mask_select=args.mask, val_dir=str(args.data),
                           image_size=384, pad=64, psize=64, seed=123, sample_indices=[args.index])
    def reset():
        ev._set_sample_seed(idx=args.index, gpu_id=0)
        ev._reset_sample_latent(gpu_id=0)
    reset()
    meas, gt, op = ev._load_sample(args.index)
    assert gt.shape[-2:] == (384, 384)
    digest = hashlib.sha256()
    for t in (meas, op.mask, op.maps):
        digest.update(t.detach().cpu().contiguous().numpy().tobytes())
    report.update(measurement_sha256=digest.hexdigest(), pb=49, sigma=[10, .003], rho=7,
                  zeta=3, steps=104, inner=10, prefix=args.mode == 'short')
    schedule, grad = recon._ve_base_schedule, torch.autograd.grad

    def run(prefix):
        calls = dict(forward=0, vjp=0)
        def count(module, inputs):
            assert inputs[0].shape == (49, 4, 64, 64) and inputs[0].requires_grad
            calls['forward'] += 1

        def counted_grad(*a, **kw):
            result = grad(*a, **kw)
            if isinstance(kw.get('inputs'), torch.Tensor) and kw['inputs'].shape[-2:] == (512, 512):
                calls['vjp'] += 1
            return result

        def levels(net, num_sigmas, sigma_min, sigma_max, rho, device):
            assert (num_sigmas, sigma_min, sigma_max, rho) == (104, .003, 10., 7.)
            t = schedule(net, num_sigmas, sigma_min, sigma_max, rho, device)
            return t[:3] if prefix else t

        hook = net.model.register_forward_pre_hook(count)
        try:
            with patch.object(recon, '_ve_base_schedule', levels), patch.object(torch.autograd, 'grad', counted_grad):
                out = ev.dps2_wrapper(inverse_op=op, measurement=meas, clean=gt, zeta=3.,
                                      pad=64, psize=64, num_steps=104, inner_loops=10)[0]
        finally:
            hook.remove()
        assert calls['forward'] == calls['vjp'] == (20 if prefix else 1040), calls
        if not torch.isfinite(out).all():
            raise ValueError('Nonfinite reconstruction')
        return calls

    for label in ['cold', 'warmup'] + ['steady_%d' % i for i in range(args.repeats)]:
        reset()
        report[label] = measure(lambda: run(label == 'warmup' or args.mode == 'short'))


def train(args, net, report):
    from training.dataset import ImageFolderDatasetX
    from training.patch_overlap_independent_loss import IndependentNoiseOverlapPatch_EDMLoss
    from torch_utils.misc import InfiniteSampler
    from torch.nn.parallel import DistributedDataParallel
    import torch.distributed as dist

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    dist.init_process_group('nccl')
    assert dist.get_world_size() == 1
    ds = ImageFolderDatasetX(str(args.data/'noisy.pt'), 512, pad=64, channels=2, imsize=384)
    assert ds.resolution == 512
    loader = iter(torch.utils.data.DataLoader(ds, sampler=InfiniteSampler(ds, seed=123), batch_size=1))
    criterion = IndependentNoiseOverlapPatch_EDMLoss(lambda_overlap=1.25, active_patch_size=64,
        noise_mode='independent', alignment_mode='symmetric', pair_geometry='identical',
        spatial_weight_mode='uniform', consistency_weight='uniform')
    net.train().requires_grad_(True)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4, betas=(.9, .999), eps=1e-8)
    ddp = DistributedDataParallel(net, device_ids=[0], broadcast_buffers=False)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    mult = {16: 64, 32: 32, 64: 16}
    avg = .2*64 + .3*32 + .5*16
    seen = 0
    def step(sizes):
        nonlocal seen
        optimizer.zero_grad(set_to_none=True)
        observed = []
        def capture(m, inputs):
            observed.append(list(inputs[0].shape))
        handle = net.register_forward_pre_hook(capture)
        try:
            for i, size in enumerate(sizes):
                with ddp.no_sync() if i < 3 else nullcontext():
                    n = mult[size]
                    images, labels = zip(*(next(loader) for _ in range(n)))
                    images = torch.cat(images).cuda().float()
                    labels = torch.cat(labels).cuda()
                    loss = criterion(net=ddp, images=images, patch_size=size, resolution=512,
                                     labels=labels, augment_pipe=None)
                    loss.sum().mul(1 / 4 / n).backward()
        finally:
            handle.remove()
        assert observed == [[mult[p]*(2 if p == 64 else 1), 2, p, p] for p in sizes], observed
        for group in optimizer.param_groups:
            group['lr'] = 1e-4 * min(seen / 10000000, 1)
        for p in net.parameters():
            if p.grad is not None:
                torch.nan_to_num(p.grad, nan=0, posinf=1e5, neginf=-1e5, out=p.grad)
        optimizer.step()
        beta = .5 ** (4*avg/max(min(500000, seen*.05), 1e-8))
        for shadow, p in zip(ema.parameters(), net.parameters()):
            shadow.copy_(p.detach().lerp(shadow, beta))
        seen += int(4 * avg)
        assert len(optimizer.state) == len(list(net.parameters()))
        return dict(patches=sizes, batches=observed, adam_states=len(optimizer.state))
    try:
        # Separate fixed-size coverage and a paired mixed accumulation using the original probabilities.
        rng = np.random.RandomState(123)
        mixed = rng.choice([16,32,64], 4, p=[.2,.3,.5]).tolist()
        report['cold'] = measure(lambda: step(mixed))
        for size in mult:
            report['warmup_%d'%size] = measure(lambda: step([size]*4))
        for i in range(args.repeats):
            for size in mult:
                report['steady_%d_P%d'%(i,size)] = measure(lambda: step([size]*4))
            report['steady_%d_mixed'%i] = measure(lambda: step(mixed))
    finally:
        dist.destroy_process_group()


def main(meter):
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['short', 'full', 'train'])
    parser.add_argument('variant', choices=['base', 'pair'])
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--mask', type=int, choices=[4,7], default=4)
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or args.repeats < 1:
        parser.error('Expose one CUDA device and use at least one steady repeat')
    if args.output.exists():
        parser.error('Use a new output path')
    os.environ.update(PADIS_PATCH_BATCH='49', PADIS_PATCH_CHECKPOINT='0')
    for name in ('NOISE_DIR','NOISE_COVARIANCE','NOISE_COMPLEX_VAR'):
        os.environ.pop(name, None)
    torch.cuda.set_device(0)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(123)
    np.random.seed(123)
    random.seed(123)
    report = dict(mode=args.mode, variant=args.variant, seed=123, mask=args.mask, index=args.index,
                  data=str(args.data.resolve()), snapshot=str(args.snapshot.resolve()), torch=torch.__version__,
                  cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(),
                  device_uuid=str(getattr(torch.cuda.get_device_properties(0),'uuid','unknown')))
    torch.cuda.synchronize()
    net = read(args.snapshot)
    structure(net, args.variant == 'pair', args.mode != 'train')
    assert all(p.dtype == torch.float32 for p in net.parameters())
    net.cuda()
    assert not any(p.requires_grad for p in net.parameters())
    torch.cuda.synchronize()
    report['load'] = dict(seconds=time.perf_counter()-started,
                          allocated_bytes=torch.cuda.max_memory_allocated(),
                          reserved_bytes=torch.cuda.max_memory_reserved(), **meter.close())
    (train if args.mode == 'train' else dps)(args, net, report)
    phases = [x for x in report.values() if isinstance(x, dict)]
    report['lifetime'] = dict(seconds=time.perf_counter()-started,
                              allocated_bytes=max(max(x['allocated_bytes'], x.get('prior_allocated',0)) for x in phases),
                              reserved_bytes=max(max(x['reserved_bytes'], x.get('prior_reserved',0)) for x in phases), **lifetime.close())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    started = time.perf_counter()
    lifetime, loading = Resident(), Resident()
    try:
        main(loading)
    finally:
        for meter in (loading, lifetime):
            if meter.thread and not meter.stop.is_set():
                meter.close()
