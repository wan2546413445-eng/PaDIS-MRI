"""Warm up and profile deployment forward and the original sample-26 DPS update."""
import argparse
import os
import pickle
import statistics
import time
import torch
from ncla_dps_step import run


def measure(path, args):
    with open(path, "rb") as f:
        net = pickle.load(f)["ema"].cuda().eval().requires_grad_(False)
    batch = int(os.getenv("PADIS_PATCH_BATCH", 49))
    torch.manual_seed(123)
    x = torch.randn(batch, 2, 64, 64, device="cuda")
    pos = torch.randn_like(x)
    elapsed = []
    with torch.no_grad():
        for iteration in range(7):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            net(x, x.new_tensor(0.1), x_pos=pos)
            torch.cuda.synchronize()
            if iteration >= 2:
                elapsed.append(time.perf_counter()-start)
    print(path, "parameters", sum(p.numel() for p in net.parameters()), "patch_batch", batch,
          "forward_median_s", statistics.median(elapsed),
          "peak_allocated_GiB", torch.cuda.max_memory_allocated()/2**30)
    del net, x, pos
    torch.cuda.empty_cache()
    run(path, args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshots", nargs=2, help="Original OPA EMA and fused NCLA EMA")
    p.add_argument("--val-dir", default=os.getenv("VAL_DIR", "/mnt/SSD2/wsy/brain_multicoil/fastmri_3T_eval/val_t1-flair_subsamp/32dB"))
    p.add_argument("--mask", type=int, default=4)
    p.add_argument("--steps", type=int, default=40)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    for snapshot in args.snapshots:
        measure(snapshot, args)
