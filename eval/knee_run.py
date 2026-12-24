"""Knee35, fixed-seed PaDIS DPS. Use only trusted checkpoints and datasets."""

import argparse, contextlib, datetime, os, pickle, subprocess, sys, traceback, platform
from pathlib import Path
from time import perf_counter as clock
import numpy as np
import torch
import knee_metrics as m
import knee_console as console

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval"), str(ROOT / "train/padis-mri")]
OUT = Path("/mnt/SSD2/wsy/PaDIS-MRI/PaDIS-MRI-recon/new_data/Knee_generalization")


def now():
    return datetime.datetime.now().astimezone().isoformat()


def args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--network", type=Path, required=True)
    p.add_argument("--val-dir", type=Path, default=m.VAL)
    p.add_argument("--output-root", type=Path, default=OUT)
    for key in ["experiment-name", "model-name"]:
        p.add_argument("--" + key, required=True)
    p.add_argument("--sample-indices", type=int, nargs="+")
    p.add_argument("--mask-select", type=int, choices=(4, 7), required=True)
    p.add_argument("--posterior", default="dps", choices=["dps"])
    p.add_argument("--device", default="cuda")
    for k, v in dict(
        num_steps=47,
        inner_loops=5,
        sigma_min=0.003,
        sigma_max=1.0,
        rho=7.0,
        zeta=3.0,
        seed=123,
        patch_size=64,
        pad=64,
        patch_batch=49,
        patch_checkpoint=0,
    ).items():
        p.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    for opt in ["dry-run", "overwrite"]:
        p.add_argument("--" + opt, action="store_true")
    return p.parse_args(argv)


def prepare(a):
    for name in [a.experiment_name, a.model_name]:
        m.check(name not in ("", ".", "..") and Path(name).name == name, name)
    a.network = a.network.resolve()
    a.val_dir = a.val_dir.resolve()
    output = a.output_root / a.experiment_name / a.model_name / f"R{a.mask_select}"
    m.protect(output, a.val_dir, a.network)
    m.reserve(output, "run", a.overwrite, True)
    m.check(
        a.network.is_file() and a.network.stat().st_size > 0,
        "Empty or missing checkpoint",
    )
    m.check(torch.device(a.device).type == "cuda", "PaDIS requires CUDA")
    m.check(
        a.num_steps >= 2
        and a.inner_loops > 0
        and 0 < a.sigma_min < a.sigma_max
        and a.rho > 0
        and a.zeta >= 0
        and np.isfinite([a.sigma_min, a.sigma_max, a.zeta, a.rho]).all(),
        "Invalid schedule",
    )
    m.check(
        a.patch_size > 0
        and 384 % a.patch_size == 0
        and a.pad == a.patch_size
        and a.patch_checkpoint in (0, 1)
        and a.patch_batch > 0
        and 0 <= a.seed < 2**32 - 1,
        "Require pad=patch size dividing 384 and valid batch/checkpoint/seed",
    )
    rows = m.cohort(a.val_dir, a.sample_indices)
    hashes = {}
    masks = {}
    for row in rows:
        i = row["sample_id"]
        d = m.sample(a.val_dir, i)
        masks[str(i)] = m.mask_hash(d[f"mask_{a.mask_select}"].numpy(), a.mask_select)
        hashes[str(i)] = m.sha(a.val_dir / f"sample_{i}.pt")
        console.sample_checked(row, d, a.mask_select)
        del d
    opt = a.network.parent / "training_options.json"
    ck = dict(
        network=str(a.network),
        sha256=m.sha(a.network),
        model=a.model_name,
        training_options=m.read(opt) if opt.is_file() else None,
    )
    posterior = {
        k: vars(a)[k]
        for k in "posterior num_steps inner_loops sigma_min sigma_max rho zeta seed patch_size pad patch_batch patch_checkpoint".split()
    }
    posterior.update(
        image_size=384,
        seed_policy="reset Python/NumPy/torch per sample then draw latent",
        initial="masked adjoint, zero pad",
        partition="getIndices random every inner step",
        dc="constant zeta / sqrt(SSE)",
        noise="dps2: noisy input each step; no Langevin kick at last level",
        updates=a.num_steps * a.inner_loops,
    )
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    manifest = a.val_dir / "manifest_knee35.csv"
    cfg = dict(
        start=now(),
        status="running",
        model=a.model_name,
        mask=a.mask_select,
        mask_hashes=masks,
        manifest=str(manifest),
        manifest_sha256=m.sha(manifest),
        data_hashes=hashes,
        rows=rows,
        posterior=posterior,
        cli=vars(a),
        protocol=m.PROTOCOL,
        commit=commit,
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        cuda=torch.version.cuda,
        visible=os.getenv("CUDA_VISIBLE_DEVICES"),
        core={
            n: m.sha(ROOT / "eval" / n)
            for n in [
                "evaluator_fixed_seed123.py",
                "recon.py",
                "denoise_padding.py",
                "inverse_operators.py",
                "utils.py",
                "knee_metrics.py",
            ]
        },
    )
    if a.dry_run:
        console.run_header(output, cfg, ck, dry_run=True)
    return output, cfg, ck


def execute(a, out, cfg):
    os.environ.update(
        PADIS_PATCH_BATCH=str(a.patch_batch),
        PADIS_PATCH_CHECKPOINT=str(a.patch_checkpoint),
        MPLBACKEND="Agg",
    )
    import dnnlib
    from evaluator_fixed_seed123 import DPSHyperEvaluator
    from recon import dps2, _ve_base_schedule

    device = torch.device(a.device)
    gpu = device.index if device.index is not None else torch.cuda.current_device()
    torch.cuda.set_device(gpu)
    sync = torch.cuda.synchronize
    cfg.update(
        gpu=gpu,
        gpu_name=torch.cuda.get_device_name(gpu),
        cudnn=torch.backends.cudnn.version(),
        device_properties=str(torch.cuda.get_device_properties(gpu)),
    )
    sync()
    start = clock()
    with dnnlib.util.open_url(str(a.network), verbose=False) as f:
        net = pickle.load(f)["ema"].cuda().eval()
    sync()
    cfg["model_load_s"] = clock() - start
    ev = DPSHyperEvaluator(
        model=net,
        mask_select=a.mask_select,
        val_dir=str(a.val_dir),
        image_size=384,
        pad=a.pad,
        psize=a.patch_size,
        seed=a.seed,
        sample_indices=[x["sample_id"] for x in cfg["rows"]],
    )
    levels = (
        _ve_base_schedule(net, a.num_steps, a.sigma_min, a.sigma_max, a.rho, device)
        .detach()
        .cpu()
        .tolist()
    )
    m.check(
        len(levels) == a.num_steps + 1
        and levels[-1] == 0
        and np.all(np.diff(levels) < 0)
        and np.allclose([levels[0], levels[-2]], [a.sigma_max, a.sigma_min]),
        "Rounded sigma schedule mismatch",
    )
    cfg["levels_with_terminal_zero"] = levels
    m.dump(out / "run_config.json", cfg)
    dest = out / "evaluate"
    for name in ["recons", "zero_filled"]:
        (dest / name).mkdir(parents=True)
    scores = []
    times = []
    for sample_index, row in enumerate(cfg["rows"], 1):
        console.sample_start(row, sample_index, len(cfg["rows"]))
        i = row["sample_id"]
        ev._set_sample_seed(idx=i, gpu_id=gpu)
        ev._reset_sample_latent(gpu_id=gpu)
        sync()
        start = clock()
        y, gt, op = ev._load_sample(i)
        sync()
        load = clock() - start
        start = clock()
        z = op.adjoint(y).detach().cpu().numpy()
        g = gt.cpu().numpy()
        sync()
        ztime = clock() - start
        torch.cuda.reset_peak_memory_stats()
        start = clock()
        recon = dps2(
            net=net,
            latents=ev.latents,
            latents_pos=ev.latents_pos,
            inverseop=op,
            measurement=y,
            clean=None,
            num_steps=a.num_steps,
            inner_loops=a.inner_loops,
            sigma_min=a.sigma_min,
            sigma_max=a.sigma_max,
            rho=a.rho,
            zeta=a.zeta,
            pad=a.pad,
            psize=a.patch_size,
            device=device,
        )[0]
        sync()
        elapsed = clock() - start
        timing = dict(
            **row,
            data_load_s=load,
            zf_and_gt_transfer_s=ztime,
            recon_time_s=elapsed,
            peak_gpu_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_gpu_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        start = clock()
        x = recon.cpu().numpy()
        np.save(dest / "recons" / f"recon_patch_{i}.npy", x)
        np.save(dest / "zero_filled" / f"zf_{i}.npy", z.squeeze())
        save = clock() - start
        start = clock()
        result = m.score(row, a.model_name, a.mask_select, g, z, x, elapsed)
        timing["metrics_s"] = clock() - start
        start = clock()
        m.plot(dest, result, [("GT", g), ("ZF", z), (a.model_name, x)])
        scores.append(result)
        m.report(dest, scores)
        timing["plot_save_s"] = save + clock() - start
        times.append(timing)
        m.write(out / "timing.csv", times)
        console.sample_result(result, timing)
        del y, gt, op, recon
    cfg.update(status="complete", complete35=len(scores) == 35)


class Tee:
    def __init__(self, stream, f):
        self.stream, self.f = stream, f

    def write(self, s):
        self.stream.write(s)
        return self.f.write(s)

    def flush(self):
        self.stream.flush()
        self.f.flush()


def main():
    a = args()
    out, cfg, ck = prepare(a)
    if a.dry_run:
        return
    m.check(torch.cuda.is_available(), "No CUDA")
    m.reserve(out, "run", a.overwrite)
    m.dump(out / "checkpoint_info.json", ck)
    m.dump(out / "run_config.json", cfg)
    with (out / "log.txt").open("w", buffering=1) as f, contextlib.redirect_stdout(
        Tee(sys.stdout, f)
    ), contextlib.redirect_stderr(Tee(sys.stderr, f)):
        try:
            console.run_header(out, cfg, ck)
            execute(a, out, cfg)
        except BaseException:
            cfg.update(status="failed", error=traceback.format_exc())
            print(cfg["error"])
            raise
        finally:
            cfg["end"] = now()
            m.dump(out / "run_config.json", cfg)


if __name__ == "__main__":
    main()
