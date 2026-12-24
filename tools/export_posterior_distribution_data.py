#!/usr/bin/env python3
"""CPU-only export of archived DPS reconstructions; optional deep provenance audit."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import csv
import hashlib
import io
import time
import json
import re
from pathlib import Path

START = time.monotonic()


def progress(msg):
    print(f"[{time.monotonic()-START:7.1f}s] {msg}", flush=True)


progress("Loading NumPy / SciPy (CPU only)...")
import numpy as np
from scipy.io import loadmat, savemat
progress("NumPy / SciPy ready")

BASE = Path("/mnt/SSD2/wsy/PaDIS-MRI/PaDIS-MRI-recon")
ROOT = (
    BASE
    / "OPA_Posterior_Analysis/04_Posterior_Compatibility/Multi_Trajectory_Average/T1FLAIR_R7_s26_47x5"
)
VAL = Path("/mnt/SSD2/wsy/brain_multicoil/fastmri_3T_eval/val_t1-flair_subsamp/32dB")
ROI = (
    BASE
    / "new_data/NSTA_CPU_analysis/R7/internal_weak_structure_profiles/sample_26_internal_1"
)
PROJECT = Path(__file__).resolve().parents[1]
MODELS = ("E0", "OPA")
A = {"files": {}, "file_metadata_only": {}, "warnings": [], "models": {}, "trajectories": []}
STRICT = False
VERIFY_SIGPY = False


def check(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def record(p):
    p = p.resolve(strict=True)
    if str(p) not in A["files"]:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for block in iter(lambda: f.read(4194304), b""):
                h.update(block)
        A["files"][str(p)] = h.hexdigest()
    return A["files"][str(p)]


def metadata_only(p):
    p = p.resolve(strict=True)
    st = p.stat()
    A["file_metadata_only"][str(p)] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def read(p):
    p = p.resolve(strict=True)
    data = p.read_bytes()
    A["files"][str(p)] = hashlib.sha256(data).hexdigest()
    return json.loads(data.decode("utf-8-sig"))


def image(p, complex_image=True):
    p = p.resolve(strict=True)
    data = p.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    check(str(p) not in A["files"] or A["files"][str(p)] == digest,
          f"Input changed during export: {p}")
    A["files"][str(p)] = digest
    x = np.load(io.BytesIO(data), allow_pickle=False)
    check(
        x.shape == (384, 384)
        and np.isfinite(x).all()
        and np.iscomplexobj(x) == complex_image,
        f"Invalid {p}: {x.shape}, {x.dtype}",
    )
    return x


def validation(p):
    progress(f"Validation GT and ACS normalization: {p}")
    if STRICT:
        progress("Strict audit: hashing validation PT")
        record(p)
    else:
        metadata_only(p)
    progress("Importing PyTorch for the single validation PT file...")
    import torch
    progress("PyTorch ready; loading validation file (CPU)...")

    # Legacy PaDIS pt files include NumPy scalars. Only use trusted local validation files.
    data = torch.load(p, map_location="cpu", weights_only=False)
    progress("Validation PT loaded; calculating ACS24 P99")
    gt = data["gt"].detach().cpu().numpy().squeeze()
    k = torch.as_tensor(data["ksp"]).clone()
    k[..., ::2, :] *= -1
    k[..., :, ::2] *= -1
    k = k.squeeze(0).numpy()
    check(
        k.ndim == 3 and k.shape[1:] == gt.shape == (384, 384), "Invalid validation grid"
    )
    # Equivalent to centered sigpy resize -> resize -> unitary ifft -> RSS.
    acs = np.zeros_like(k)
    acs[:, 180:204, 180:204] = k[:, 180:204, 180:204]
    rss = np.sqrt(
        np.sum(
            abs(np.fft.ifft2(np.fft.ifftshift(acs, axes=(-2, -1)), norm="ortho")) ** 2,
            axis=0,
        )
    )
    norm = float(np.percentile(rss, 99))
    check(np.isfinite(norm) and norm > 0, "Invalid ACS scale")
    # Output shift in centered IFFT is a pixel permutation, so RSS P99 is
    # unchanged. Keep the original SigPy cross-check as an optional audit.
    if VERIFY_SIGPY or STRICT:
        progress("Optional SigPy normalization cross-check")
        try:
            import sigpy as sp
        except ImportError:
            A["warnings"].append("SigPy absent; NumPy ACS implementation used.")
        else:
            a = sp.resize(sp.resize(k, (len(k), 24, 24)), k.shape)
            v = float(np.percentile(abs(sp.rss(sp.ifft(a, axes=(-2, -1)), axes=(0,))), 99))
            check(np.isclose(norm, v, rtol=2e-5, atol=0), "SigPy/NumPy ACS mismatch")
            norm = v
            A["sigpy_crosscheck"] = "passed"
    else:
        A["sigpy_crosscheck"] = "not requested; same NumPy centered ACS formula"
    progress(f"ACS P99 = {norm:.9g}")
    A.update(
        acs=24,
        p99=norm,
        divisor=norm + 1e-9,
        preprocessing_norm_metadata=str(data.get("norm_consts_99", "missing")),
    )
    return gt, norm + 1e-9


def profile(d, g):
    if not d.exists():
        A["warnings"].append("Fixed profile absent. B fixed points and C/ROI skipped.")
        return {}
    meta = read(d / "line_coordinates.json")
    check(int(str(meta["sample"]).replace("sample_", "")) == 26, "ROI sample mismatch")
    p = d / "profiles.csv"
    record(p)
    with p.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = {k.lower().strip(): k for k in rows[0]}
    gtkeys = [
        keys[k]
        for k in (
            "gt",
            "gt_norm",
            "gt_normalized",
            "gt_magnitude",
            "gt_mag",
            "gt_value",
        )
        if k in keys
    ]
    check(len(gtkeys) == 1, "Ambiguous GT column")
    a = np.array([[r[keys["x"]], r[keys["y"]]] for r in rows], float)
    center = np.array([meta["x"], meta["y"]], float)
    check(
        np.all(a == np.round(a)) and np.all(center == np.round(center)),
        "Noninteger ROI",
    )
    xy = a.astype(int)
    c = center.astype(int)
    step = np.diff(xy, axis=0)
    check(
        len(xy) >= 2
        and abs(step[0]).sum() == 1
        and np.all(step == step[0])
        and np.array_equal(xy[[0, -1]], [meta["start_xy"], meta["end_xy"]])
        and np.any((xy == c).all(1)),
        "Profile geometry mismatch",
    )
    check(
        np.all((c >= 32) & (c <= 352)) and np.all((xy >= c - 32) & (xy < c + 32)),
        "Invalid P64",
    )
    gt = abs(g[xy[:, 1], xy[:, 0]])
    ref = np.array([r[gtkeys[0]] for r in rows], float)
    scales = {"peak": abs(g).max(), "native": 1.0, "ACS": A["divisor"]}
    matches = [
        k for k, v in scales.items() if np.allclose(gt / v, ref, rtol=1e-5, atol=1e-6)
    ]
    check(matches, "Fixed profile GT mismatch. Check scale, orientation and sample.")
    A.update(profile=meta, profile_scale_matches=matches)
    return {"line_xy": xy + 1, "center_xy": c + 1}


def inspect(root):
    progress("Scanning archived experiment metadata")
    A["project_sources"] = {}
    for pattern in (
        "tools/*trajectory*py",
        "tools/*ensemble*py",
        "tools/*spatial_gain*py",
        "eval/recon.py",
        "eval/evaluator_fixed_seed123.py",
        "eval/denoise_padding.py",
        "denoise_padding.py",
    ):
        for p in PROJECT.glob(pattern):
            A["project_sources"][str(p)] = record(p)
    A["validation_file_exists"] = (Path(A["paths"]["val"]) / "sample_26.pt").is_file()
    A["profile_dir_exists"] = Path(A["paths"]["roi"]).is_dir()
    check(root.is_dir(), f"Archive unavailable: {root}")
    progress(f"Scanning {root}")
    files = sorted(p for p in root.rglob("*") if p.is_file())
    progress(f"Archive inventory: {len(files)} files")
    A["inventory"] = [str(p.relative_to(root)) for p in files]
    A["state_candidates"] = [
        str(p)
        for p in files
        if p.suffix.lower() in (".pt", ".pth", ".npz", ".mat", ".h5", ".hdf5", ".npy")
        and not re.fullmatch(
            r"(gt|recon|espirit_mask|(?:complex|magnitude)_mean_K\d+|(?:complex|magnitude)_std|mean_abs_error)\.npy",
            p.name,
        )
    ]
    A["run_configs"] = {
        str(p): read(p)
        for p in files
        if p.name.startswith("run_config") and p.suffix == ".json"
    }
    A["config_candidates"] = [str(p) for p in files if p.name == "config.json"]
    A["state_index"] = (
        str(root / "states.csv") if (root / "states.csv").exists() else None
    )
    for p in files:
        if p.name in (
            "config.json",
            "metrics.json",
            "measurement.json",
            "sigma_schedule.json",
        ):
            A.setdefault("metadata", {})[str(p)] = read(p)
        if STRICT and p.name in ("gt.npy", "recon.npy", "espirit_mask.npy"):
            v = np.load(p, mmap_mode="r", allow_pickle=False)
            A.setdefault("array_headers", {})[str(p)] = [list(v.shape), str(v.dtype)]


def archive(root, m, val):
    candidates = []
    for path in A["config_candidates"]:
        p = Path(path)
        cfg = A["metadata"][path]
        pr = cfg.get("protocol", {})
        if (
            pr.get("model") == m
            and pr.get("dataset") == "T1FLAIR"
            and pr.get("mask") == 7
            and 26 in pr["samples"]
        ):
            candidates.append((p, cfg))
    check(
        len(candidates) == 1,
        f"{m}: expected one sweep config.json, found {len(candidates)}. Narrow --root.",
    )
    cp, cfg = candidates[0]
    progress(f"{m}: selected config {cp}")
    pr = cfg["protocol"]
    for file, extra in A["run_configs"].items():
        if Path(file).parent not in (cp.parent, cp.parent / "sample_26", root):
            continue
        params = extra.get("protocol", extra)
        for field in (
            "dataset",
            "mask",
            "steps",
            "inner",
            "sigma_min",
            "sigma_max",
            "rho",
            "pad",
            "psize",
            "zeta",
            "size",
        ):
            if field in params:
                check(params[field] == pr[field], f"Conflicting {field} in {file}")
        if Path(file).parent != root:
            for field in ("model", "seeds"):
                if field in params:
                    check(params[field] == pr[field], f"Conflicting {field} in {file}")
            if "weight_sha256" in extra:
                check(
                    extra["weight_sha256"] == cfg["weight_sha256"],
                    f"Conflicting checkpoint in {file}",
                )
    d = cp.parent / "sample_26"
    seeds = pr["seeds"]
    check(
        len(seeds) == len(set(seeds)) == 10
        and all(type(s) == int and 0 <= s < 2**32 - 1 for s in seeds),
        f"{m}: need 10 distinct seeds",
    )
    check(
        {p.name for p in d.glob("seed_*") if p.is_dir()}
        == {f"seed_{s}" for s in seeds},
        "Seed directories differ",
    )
    check(
        pr["size"] == 384 and Path(cfg["val_dir"]).resolve() == val.resolve(),
        "Validation path/grid mismatch",
    )
    wp = Path(cfg["weight"])
    check(re.fullmatch(r"[a-fA-F0-9]{64}", cfg["weight_sha256"]), f"{m}: invalid recorded checkpoint digest")
    if STRICT:
        progress(f"{m}: strict checkpoint SHA256 (large file): {wp}")
        check(record(wp) == cfg["weight_sha256"], f"{m}: checkpoint digest mismatch")
        digest_status = "recomputed and matched"
    else:
        # This is analysis of existing arrays, not model inference. Do not
        # reread hundreds of MB of weights merely to reproduce the digest.
        if wp.is_file():
            metadata_only(wp)
        else:
            A["warnings"].append(f"{m}: recorded checkpoint path not available: {wp}")
        digest_status = "archive digest only; current checkpoint content not rehashed"
        progress(f"{m}: using archived checkpoint digest (no weight read)")
    match = re.search(r"snapshot-(\d+)", wp.name)
    check(match and 4750 <= int(match[1]) <= 5250, f"Verify checkpoint age: {wp}")
    opts = wp.parent / "training_options.json"
    ms = read(d / "measurement.json")
    check(
        ms["mask"] == 7 and re.fullmatch("[a-fA-F0-9]{64}", ms["sha256"]),
        "Measurement metadata",
    )
    schedule = np.array(read(cp.parent / "sigma_schedule.json"), float)
    check(
        len(schedule) == pr["steps"] + 1
        and schedule[-1] == 0
        and (np.diff(schedule) < 0).all()
        and np.allclose(schedule[[0, -2]], [pr["sigma_max"], pr["sigma_min"]]),
        "Schedule mismatch",
    )
    A["models"][m] = {
        "config": cfg,
        "measurement": ms,
        "schedule": schedule.tolist(),
        "training_options": read(opts) if opts.exists() else None,
        "checkpoint_kimg": int(match[1]),
        "checkpoint_digest_status": digest_status,
    }
    if not opts.exists():
        A["warnings"].append(
            f"{m}: training_options.json absent, label relies on archive"
        )
    g = image(d / "gt.npy")
    w = image(d / "espirit_mask.npy", False).astype(float)
    check(np.all(w >= 0) and w.max() > 0, "Invalid ESPIRiT weights")
    for mask in ms.get("espirit_sources", []):
        if Path(mask).exists():
            record(Path(mask))
            check(
                np.allclose(
                    np.load(mask, allow_pickle=False).squeeze().real,
                    w,
                    rtol=1e-5,
                    atol=1e-6,
                ),
                "Source mask mismatch",
            )
    return d, seeds, g, w


def verify(g, w, x, r):
    for name, weight in [("psnr", 1.0), ("fg_psnr", w)]:
        ref = abs(g).astype(float) * weight
        mse = np.mean((abs(x).astype(float) * weight - ref) ** 2)
        psnr = 10 * np.log10(np.ptp(ref) ** 2 / mse)
        check(abs(psnr - r[name]) < 2e-4, f"{name} mismatch: {psnr} vs {r[name]}")
    z = np.vdot(g.astype(complex) * w, x.astype(complex) * w)
    coh = abs(z) / (np.linalg.norm(g * w) * np.linalg.norm(x * w))
    phi = np.angle(z, deg=True)
    check(np.isfinite([coh, phi]).all(), "Undefined phase")
    return float(phi), float(coh)


def stages(root, seeds, scale, out):
    p = root / "states.csv"
    if not p.exists():
        A["warnings"].append(
            "No states.csv. See state_candidates. No intermediate distribution inferred."
        )
        return
    record(p)
    with p.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    states = {}
    unique_paths = set()
    expected = {m: set(v) for m, v in seeds.items()}
    for r in rows:
        model = r["model"]
        level = int(r["level0"])
        schedule = A["models"][model]["schedule"]
        check(
            0 <= level < len(schedule) - 1
            and np.isclose(float(r["sigma"]), schedule[level])
            and r["kind"] in ("xt", "x0hat")
            and r["scale"] == "native"
            and r["measurement_sha256"] == A["models"][model]["measurement"]["sha256"]
            and r["weight_sha256"] == A["models"][model]["config"]["weight_sha256"],
            "State metadata",
        )
        check(
            int(r["seed"]) in expected[model]
            and r["timing"] == "before_inner1"
            and r["sample"] == "26"
            and r["dataset"] == "T1FLAIR"
            and r["mask"] == "7",
            "Wrong state identity",
        )
        key = (level, r["kind"], model, int(r["seed"]))
        path = root / r["path"]
        check(
            key not in states
            and path.name != "recon.npy"
            and record(path) == r["sha256"],
            "Duplicate or invalid state",
        )
        check(path.resolve() not in unique_paths, "State file reused")
        unique_paths.add(path.resolve())
        states[key] = path
    levels = sorted({k[0] for k in states})
    check(
        len(levels) >= 2 and len(states) == 40 * len(levels), "Incomplete stage cohort"
    )
    check(len(levels) <= 8, "Select at most 8 recorded levels for CPU/MAT v5 export")
    arrays = []
    seen = {r["array_hash"] for r in A["trajectories"]}
    for level in levels:
        pair = []
        for kind in ("xt", "x0hat"):
            batch = []
            for m in MODELS:
                for s in seeds[m]:
                    v = image(states[level, kind, m, s]).astype(complex)
                    h = hashlib.sha256(v.tobytes()).hexdigest()
                    if h in seen and level != levels[0]:
                        A["warnings"].append(
                            f"Repeated state at {level},{kind},{m},{s}. Check shared RNG."
                        )
                    check(
                        h not in {r["array_hash"] for r in A["trajectories"]},
                        "Final result reused as state",
                    )
                    seen.add(h)
                    batch.append(abs(v) / scale)
            pair.append(np.stack(batch, 2))
        arrays.append(np.stack(pair, 3))
    out.update(
        states=np.stack(arrays, 4),
        levels=np.array(levels),
        sigmas=np.array(A["models"]["E0"]["schedule"])[levels],
    )
    A["states"] = rows


def reference(out, folder):
    """Independent image-space check. No PCA or synthesized observations."""
    rows = []
    metrics = []
    for space in ["Magnitude", "Complex"]:
        a, b = ("magnitude", "gtmag") if space == "Magnitude" else ("X", "gt")
        for region in ["Full", "Foreground"]:
            w = out["W"] if region == "Foreground" else np.ones_like(out["W"])
            for i, m in enumerate(MODELS):
                x = out[a][:, :, :, i]
                g = out[b]
                mu = x.mean(axis=2)
                bias = float(np.mean(abs((mu - g) * w) ** 2))
                var = float(np.mean(abs((x - mu[:, :, None]) * w[:, :, None]) ** 2))
                mse = float(np.mean(abs((x - g[:, :, None]) * w[:, :, None]) ** 2))
                check(
                    np.isclose(bias + var, mse, rtol=1e-11, atol=0),
                    "Image-space identity failed",
                )
                metrics.append([bias, var, mse, bias - var / 9, 10 * var / 9])
                rows.append([space, region, m, *metrics[-1]])
    out["reference_D"] = np.array(metrics)
    with (folder / "reference_D.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["space", "region", "model", "B10sq", "V10", "MSE", "BsqIID", "VIID"]
        )
        writer.writerows(rows)


def export(a):
    progress("Checking E0/OPA protocols, GT, masks and recorded checkpoint identities")
    folders, seeds = {}, {}
    for m in MODELS:
        folders[m], seeds[m], gt, mask = archive(a.root, m, a.val)
        if m == "E0":
            g, w = gt, mask
        else:
            check(
                np.array_equal(g, gt) and np.array_equal(w, mask), "GT or mask differs"
            )
    A["same_seed_set"] = set(seeds["E0"]) == set(seeds["OPA"])
    if not A["same_seed_set"]:
        A["warnings"].append("E0/OPA seed sets differ; do not interpret as paired seeds.")
    e, o = [A["models"][m] for m in MODELS]
    check(
        e["measurement"]["sha256"] == o["measurement"]["sha256"]
        and e["schedule"] == o["schedule"],
        "Acquisition or schedule differs",
    )
    ce, co = e["config"], o["config"]
    for k in (
        "steps",
        "inner",
        "zeta",
        "rho",
        "pad",
        "psize",
        "seed_policy",
        "sigma_max",
        "sigma_min",
    ):
        check(ce["protocol"][k] == co["protocol"][k], f"Unmatched {k}")
    check(ce["weight_sha256"] != co["weight_sha256"], "Same weights")
    for k in ("source_sha256", "patch_batch", "patch_checkpoint"):
        check(ce[k] == co[k], f"Unmatched {k}")
    for name, h in ce["source_sha256"].items():
        if not any(
            Path(p).stem == name and digest == h
            for p, digest in A["project_sources"].items()
        ):
            A["warnings"].append(
                f"Current project source differs or unavailable: {name}"
            )
    native, scale = validation(a.val / "sample_26.pt")
    if np.array_equal(native, g):
        divisor = scale
        A["archive_scale"] = "native GT, sweep writer stores recon in same units"
    elif np.allclose(g, native / scale, rtol=2e-6, atol=1e-8) and abs(scale - 1) > 1e-5:
        divisor = 1.0
        A["archive_scale"] = "already ACS-normalized GT; verified against pt"
    else:
        raise ValueError("Archived GT differs from validation GT or scale is ambiguous")
    A["archive_divisor"] = divisor
    progress("Checking fixed weak-structure ROI")
    out = profile(a.roi, native)
    stacks, paths, hashes = [], [], set()
    for m in MODELS:
        d = folders[m]
        stack = []
        for i, s in enumerate(seeds[m], 1):
            progress(f"{m}: trajectory {i}/10, seed={s}")
            p = d / f"seed_{s}" / "recon.npy"
            r = read(p.with_name("metrics.json"))
            check(
                (r["seed"], r["sample"], r["model"]) == (s, 26, m),
                f"Identity mismatch {p}",
            )
            if s == 123:
                check(
                    0
                    <= r["archive_relative_mag_l2"]
                    <= A["models"][m]["config"]["archive_tol"],
                    "Reference audit failed",
                )
            x = image(p)
            h = hashlib.sha256(x.astype(complex).tobytes()).hexdigest()
            check(h not in hashes, f"Duplicate reconstruction {p}")
            hashes.add(h)
            phi, coh = verify(g, w, x, r)
            warning = abs(phi) > 5 or coh < 0.95
            if warning:
                A["warnings"].append(
                    f"Review complex phase {m}/{s}: {phi:.3f} deg, coherence {coh:.5f}"
                )
            A["trajectories"].append(
                {
                    "model": m,
                    "seed": s,
                    "path": str(p),
                    "array_hash": h,
                    "phase_deg": phi,
                    "coherence": coh,
                    "phase_flag": warning,
                    "fg_psnr": r["fg_psnr"],
                    "psnr": r["psnr"],
                }
            )
            stack.append(x)
            paths.append(str(p))
        x = np.stack(stack, axis=2).astype(complex)
        for tag, mean in [("complex", x.mean(2)), ("magnitude", abs(x).mean(2))]:
            p = d / f"{tag}_mean_K10.npy"
            if p.exists():
                check(
                    np.allclose(image(p, tag == "complex"), mean, rtol=1e-6, atol=1e-8),
                    f"Mean differs {p}",
                )
        stacks.append(x)
    raw = np.stack(stacks, axis=3)
    out.update(
        raw=raw,
        raw_gt=g,
        gt=g.astype(complex) / divisor,
        X=raw / divisor,
        magnitude=abs(raw) / divisor,
        gtmag=abs(g.astype(complex)) / divisor,
        W=w,
        seeds=np.array([seeds[m] for m in MODELS], dtype=np.int64).T,
        paths=np.array(paths, dtype=object).reshape(2, 10).T,
        acs_p99=scale - 1e-9,
        phase_flag=any(r["phase_flag"] for r in A["trajectories"]),
    )
    progress("Computing independent image-space bias/variance reference")
    reference(out, a.out)
    if A["state_index"] and not a.skip_states:
        progress("Checking archived intermediate states")
        try:
            stages(a.root, seeds, scale, out)
        except (OSError, KeyError, ValueError) as exc:
            A["warnings"].append("Stage analysis skipped: " + str(exc))
    elif a.skip_states:
        A["warnings"].append("Intermediate states skipped by --skip-states; final distributions unaffected.")
    else:
        A["warnings"].append(
            "No states.csv. Inspect state_candidates before inferring availability."
        )
    with (a.out / "trajectories.csv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(A["trajectories"][0]))
        wr.writeheader()
        wr.writerows(A["trajectories"])
    A["mat_fields"] = {k: list(np.shape(v)) for k, v in out.items()}
    out["audit_json"] = json.dumps({**A, "status": "assembled"}, ensure_ascii=False)
    tmp = a.out / "posterior.partial.mat"
    for k, v in out.items():
        check(
            np.asarray(v).nbytes < 2**31 - 1024,
            f"{k} too large for MAT v5. Select fewer archived levels.",
        )
    progress(f"Writing MATLAB data: {tmp}")
    savemat(str(tmp), out, oned_as="column")
    progress("MAT written; verifying roundtrip of key arrays")
    back = loadmat(str(tmp), variable_names=["X", "gt", "W", "seeds", "magnitude"])
    for k in ("X", "gt", "W", "seeds", "magnitude"):
        check(k in back and np.array_equal(back[k], out[k]), "MAT roundtrip " + k)
    tmp.replace(a.out / "posterior.mat")
    progress(f"MAT verified: {a.out / 'posterior.mat'}")


def main():
    global STRICT, VERIFY_SIGPY
    p = argparse.ArgumentParser(description=__doc__)
    for k, d in [
        ("root", ROOT),
        ("val", VAL),
        ("roi", ROI),
        ("out", Path("posterior_s26")),
    ]:
        p.add_argument("--" + k, type=Path, default=d)
    p.add_argument("--inspect-only", action="store_true")
    p.add_argument("--strict-audit", action="store_true", help="Rehash checkpoint and validation PT; slower I/O.")
    p.add_argument("--verify-sigpy", action="store_true", help="Independently cross-check ACS P99 via SigPy.")
    p.add_argument("--skip-states", action="store_true", help="Only export final reconstructions, not intermediate states.")
    a = p.parse_args()
    STRICT, VERIFY_SIGPY = a.strict_audit, a.verify_sigpy
    progress(f"Audit mode: {'strict' if STRICT else 'fast (archive checkpoint digest, full recon checks)'}")
    for k in ("root", "val", "roi", "out"):
        setattr(a, k, getattr(a, k).expanduser().resolve())
    check(
        a.out != a.root and a.root not in a.out.parents,
        "Place outputs outside the source archive",
    )
    check(
        not (a.out / "posterior.mat").exists(),
        "Use a fresh --out to preserve previous data",
    )
    a.out.mkdir(parents=True, exist_ok=True)
    A.update(
        paths={k: str(v) for k, v in vars(a).items()},
        status="checking",
        script=record(Path(__file__)),
        audit_mode="strict" if STRICT else "fast",
        checkpoint_hash_recomputed=STRICT,
    )
    progress(f"Output directory: {a.out}")
    try:
        inspect(a.root)
        if not a.inspect_only:
            export(a)
        A["status"] = "inventory only" if a.inspect_only else "exported"
        print(A["status"], a.out)
        for warning in A["warnings"]:
            print("WARNING", warning)
    except Exception as exc:
        A.update(status="failed", error=str(exc))
        raise
    finally:
        (a.out / "audit.json").write_text(
            json.dumps(A, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
