
#!/usr/bin/env python3
"""PaDIS Brain 26 R7 NRE mechanism diagnosis. Offline forward only.

Place in PaDIS_UNet_Mechanism_Diagnostics/tools. Run with --help.
Expected defaults are from the experiment04 Brain replay metadata and the NRE run launcher.
All files must be trusted. No training, DPS replay, state capture or feature dumps.

Run from the project root:
  CUDA_VISIBLE_DEVICES=1 python -u PaDIS_UNet_Mechanism_Diagnostics/tools/diagnose_nre_condition_utilization.py --smoke
  CUDA_VISIBLE_DEVICES=1 python -u PaDIS_UNet_Mechanism_Diagnostics/tools/diagnose_nre_condition_utilization.py

Interpret the CSV within case_id. Normal metrics have no prefix. For All models
the neutral_ prefix means zeroing only the four actual-scale channels entering
SongUNet. For any error, condition_ = neutral - normal, total_ = baseline -
normal, remaining_ = baseline - neutral. Score gains use the reverse signs.
Active models keep their archived gate and have only the total comparison.
The condition may be out of distribution when ablated; remaining_ does not
identify an independent backbone effect. The state source is not the predictor.

Features use per-component RMS over actual covering tiles (Encoder last P64
block, Middle in1, Decoder last P64 block). F uses stitched real channels,
D uses complex RMS. True noise is the newly injected field only. The NRE
target uses H(noise) in actual units and normalized_training_MSE uses the
original sigma times kernel-norm denominator. Ideal inputs use a single
512-square noise field per draw shared across ROI, sigma and model. Fixed
posterior states have their own actual grid, residual history and complex
noise convention. Their sigma labels do not guarantee matched noise energy.
Only inspect explicitly selected folders. If high sigma is absent the run
is labeled partial and no synthetic or newly acquired states are substituted.
"""

import argparse, ast, csv, hashlib, io, json, math, pickle, re, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = Path(__file__).resolve().parents[1]
ROOT = Path("/mnt/SSD2/wsy/PaDIS-MRI")
RUNS = ROOT / "PaDIS-MRI-runs"
ARCHIVE = (
    ROOT
    / "PaDIS-MRI-recon/new_data/DPS_jacobian_residual_E0_OPA_R7_s26_47x5_20261212_222841"
)
VAL = Path("/mnt/SSD2/wsy/brain_multicoil/fastmri_3T_eval/val_t1-flair_subsamp/32dB")
E0_FILE = (
    RUNS
    / "WDR/E0_C128_baseline_train_1000kimg/00000-resume-from-500k/network-snapshot-001000.pkl"
)
OPA_FILE = (
    RUNS
    / "overlap_independent_training-runs/brain/32dB/overnight_overlap_independent_center_symmetric_lam2p5_active64_bgpu1_s16s32s64_p020305_b4_seed123_geomidentical_spatialuniform/00000-aapm_3-uncond-ddpmpp-pedm-gpus1-batch4-fp32-overlap-independent-center-lam2p5-p64-align-symmetric-geom-identical-spatial-uniform/network-snapshot-001016.pkl"
)
NRE_DIRS = {
    "E0-NRE-Active": "E0_NRE/C128_E0_NRE-Active_smax0p3_Tail20_P64_1000kimg_train",
    "E0-NRE-All": "E0_NRE/C128_E0_NRE-All_Tail20_P64_1000kimg_train",
    "OPA-NRE-Active": "OPA_NRE/C128_OPA1.25_NRE-Active_smax0p3_Tail20_P64_1000kimg_train",
    "OPA-NRE-All": "OPA_NRE/C128_OPA1.25_NRE-All_Tail20_P64_1000kimg_train",
}

SOURCE_DIGEST = {
    "E0": "052e56c8285dd40260943d44acf9606df051671e2037dc3b39db6bfb69b66afc",
    "OPA": "6d431f3e73188b2d15beec572bdc62569d3201ddf6e31c6fa56ca9d35ac5218f",
}
FAMILIES = ("E0", "OPA")
ALL = ("E0-NRE-All", "OPA-NRE-All")
ACTIVE = ("E0-NRE-Active", "OPA-NRE-Active")
MODELS = FAMILIES + ALL + ACTIVE
COLORS = dict(
    zip(MODELS, ["#758fa6", "#ba8672", "#1664ac", "#cd4b15", "#238778", "#785493"])
)
STAGES = ("Encoder", "Middle", "Decoder", "F", "D")
LATE = ((35, 1), (37, 3), (39, 5))
START = time.perf_counter()


def need(x, msg):
    if not x:
        raise ValueError(str(msg))


def log(*args):
    print(*args, flush=True)


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def parse():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--project", type=Path, default=BASE.parent)
    p.add_argument("--val", type=Path, default=VAL)
    p.add_argument(
        "--roi",
        type=Path,
        default=BASE / "roi.json",
        help="Brain:26, flat/weak/strong, [x,y] in unpadded 384 grid",
    )
    p.add_argument("--brain-states", type=Path, default=ARCHIVE)
    p.add_argument("--e0", type=Path, default=E0_FILE)
    p.add_argument("--opa", type=Path, default=OPA_FILE)
    p.add_argument(
        "--runs",
        type=Path,
        default=RUNS,
        help="Root for the four known NRE run subdirectories",
    )
    p.add_argument(
        "--nre-weights",
        type=Path,
        nargs=4,
        metavar=("E_ALL", "O_ALL", "E_ACTIVE", "O_ACTIVE"),
    )
    p.add_argument("--out", type=Path, default=BASE / "results/experiment05_nre")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Weak ROI, one draw at 0.01 and 0.5, one late and one high state per source if available",
    )
    a = p.parse_args()
    if a.smoke:
        a.out = a.out.with_name(a.out.name + "_smoke")
    a.notes = []
    a.gaps = []
    need(not a.out.exists() or not any(a.out.iterdir()), "Choose an empty --out")
    sys.path[:0] = [str(a.project / t) for t in ("train/padis-mri", ".", "eval")]
    if a.device.startswith("cuda"):
        need(torch.cuda.is_available(), "CUDA unavailable. Use --device cpu for CPU.")
        torch.cuda.set_device(
            torch.device("cuda:0" if a.device == "cuda" else a.device)
        )
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return a


def check_code(a):
    # Read local code without importing the reconstruction stack or invoking BART.
    tree = ast.parse((a.project / "eval/recon.py").read_text())
    fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "dps2"
    )
    body = re.sub(r"\s+", "", ast.unparse(fn))
    for eq in (
        "alpha=0.5*t_cur**2",
        "x_noisy=x+t_cur*randn_like(x)",
        "score=(D_cplx-x_noisy)/t_cur**2",
        "x=x+alpha/2*score",
    ):
        need(eq in body, f"Review dps2: {eq} changed")
    pad = re.sub(r"\s+", "", (a.project / "eval/denoise_padding.py").read_text())
    need("nre_halo=tiles(x_hat,coords)" in pad, "Unexpected project halo interface")
    from training import networks_opa_nre as api

    need(
        api.HALO == 7
        and api.ARCH == "NRE_F4_central_xy_v1"
        and api.DIRECTIONS == [(0, 1), (1, 0)],
        "Unexpected NRE definition",
    )
    a.api = api
    loss = re.sub(
        r"\s+",
        "",
        (
            a.project / "train/padis-mri/training/patch_overlap_independent_loss.py"
        ).read_text(),
    )
    recognized = all(
        t in loss
        for t in [
            "edm_loss=0.5*(edm_loss_1+edm_loss_2)",
            "weighted_auxiliary=self.lambda_overlap*auxiliary_loss",
            "aux_per_pair=aux_pixel.mean(dim=(1,2,3),keepdim=True)",
            "aux_pixel=weight*confidence*(D_boundary-D_interior).square()",
            "returnedm_loss+weighted_auxiliary",
        ]
    )
    a.notes.append(
        "Local OPA: "
        + (
            "0.5*(EDM1+EDM2) + lambda * mean(weighted overlap MSE)."
            if recognized
            else "current loss not recognized."
        )
    )
    a.notes.append(
        "OPA effective strength: unverified. Historical loss revisions not bound to these snapshots; no lambda conversion or causal interaction claim."
    )


def resolve(a):
    paths = {"E0": a.e0, "OPA": a.opa}
    for i, m in enumerate(ALL + ACTIVE):
        if a.nre_weights:
            paths[m] = a.nre_weights[i]
        else:
            hits = list((a.runs / NRE_DIRS[m]).glob("*/network-snapshot-001000.pkl"))
            need(
                len(hits) == 1,
                f"{m}: expected one checkpoint in {a.runs / NRE_DIRS[m]}, got {len(hits)}. Set --nre-weights.",
            )
            paths[m] = hits[0]
    specs = {}
    for m, path in paths.items():
        path = path.resolve(strict=True)
        match = re.fullmatch(r"network-snapshot-(\d+)\.pkl", path.name)
        need(
            match and 980 <= int(match[1]) <= 1050,
            f"{m} requires ~1000 kimg, got {path}",
        )
        cfg = read(path.parent / "training_options.json")
        kw = cfg["network_kwargs"]
        loss = cfg["loss_kwargs"]
        mode = "all" if m in ALL else "active" if m in ACTIVE else "none"
        need(
            kw["model_type"] == "SongUNet"
            and kw["model_channels"] == 128
            and list(kw["channel_mult"]) == [2, 2, 2]
            and not any(
                kw.get(k)
                for k in (
                    "lsc_branches",
                    "balanced_lsc",
                    "wdr",
                    "ncla",
                    "nsta",
                    "na_lsc",
                    "lsc_gr",
                    "decoder_cga",
                    "use_global_cross_attention",
                )
            ),
            path,
        )
        need(
            kw["class_name"].split(".")[-1]
            == ("Patch_EDMPrecond" if mode == "none" else "OPANRE"),
            kw,
        )
        if mode != "none":
            need(
                kw["nre_mode"] == mode
                and math.isclose(float(kw["nre_sigma_max"]), 0.3, abs_tol=1e-6),
                kw,
            )
        lam = float(loss.get("lambda_overlap", 0))
        if m.startswith("OPA"):
            need(
                lam > 0
                and loss["class_name"].endswith(".IndependentNoiseOverlapPatch_EDMLoss")
                and all(
                    loss.get(k) == v
                    for k, v in dict(
                        pair_geometry="identical",
                        noise_mode="independent",
                        alignment_mode="symmetric",
                        spatial_weight_mode="uniform",
                        active_patch_size=64,
                    ).items()
                )
                and loss.get("consistency_weight", "uniform") == "uniform",
                loss,
            )
        else:
            need(
                lam == 0
                and not any(loss.get(k, 0) for k in ("rho", "gamma", "lambda_agg")),
                loss,
            )
            if mode != "none":
                need(loss["class_name"].endswith(".SinglePatchNRE_EDMLoss"), loss)
        specs[m] = dict(
            checkpoint=str(path),
            training_kimg=int(match[1]),
            lambda_overlap=lam,
            loss_class=loss["class_name"],
            nre_mode=mode,
            nre_origin=str(kw.get("nre_checkpoint", "")),
            sigma_data=float(kw.get("sigma_data", 0.5)),
        )
        a.notes.append(f"{m} λ={lam:g} {path} NRE={specs[m]['nre_origin']}")
    need(len({v["checkpoint"] for v in specs.values()}) == 6, "Duplicate model paths")
    return specs


def load(a, m, spec, reference):
    log("Loading", m, spec["training_kimg"], "kimg")
    if m in FAMILIES:
        # Hash the bytes already needed for pickle, no second checkpoint read.
        raw = Path(spec["checkpoint"]).read_bytes()
        spec["baseline_sha256"] = hashlib.sha256(raw).hexdigest()
        matched = spec["baseline_sha256"] == SOURCE_DIGEST[m]
        a.notes.append(f"{m} matches experiment04 source digest: {matched}")
        if not matched:
            log("WARNING: alternate ~1000 kimg baseline", m)
        with io.BytesIO(raw) as f:
            n = pickle.load(f)["ema"].eval()
        del raw
    else:
        with open(spec["checkpoint"], "rb") as f:
            n = pickle.load(f)["ema"].eval()
    has = m not in FAMILIES
    need(
        getattr(n, "uses_nre", False) == has
        and n.out_channels == 2
        and n.img_channels == (8 if has else 4)
        and n.img_resolution == 512
        and n.sigma_data == spec["sigma_data"] == 0.5,
        "Unexpected patch EMA",
    )
    need(
        getattr(n, "_orig_class_name", type(n).__name__)
        == ("OPANRE" if has else "Patch_EDMPrecond")
        and getattr(n.model, "_orig_class_name", type(n.model).__name__) == "SongUNet",
        "Wrong EMA type",
    )
    if has:
        need(
            n.nre_mode == spec["nre_mode"]
            and abs(n.nre_sigma_max - 0.3) < 1e-6
            and not n.nre.training
            and not any(p.requires_grad for p in n.nre.parameters()),
            "NRE policy or freeze mismatch",
        )
        need(n.nre.width == 32 and n.nre.sigma_data == 0.5, "F4 config mismatch")
        kernels = torch.zeros(4, 1, 3, 3)
        kernels[::2, 0, 1, 2] = 1
        kernels[::2, 0, 1, 0] = -1
        kernels[1::2, 0, 2, 1] = 1
        kernels[1::2, 0, 0, 1] = -1
        torch.testing.assert_close(n.nre.kernels.cpu(), kernels, atol=0, rtol=0)
        torch.testing.assert_close(
            n.nre.norms.cpu(),
            kernels.square().sum((1, 2, 3)).sqrt().view(1, 4, 1, 1),
            atol=0,
            rtol=0,
        )
        h = hashlib.sha256()
        for k, v in sorted(n.nre.state_dict().items()):
            h.update(str((k, v.shape, v.dtype)).encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        spec["frozen_sha256"] = h.hexdigest()
        if reference:
            need(
                reference == spec["frozen_sha256"],
                f"Different embedded F4 parameters: {m}; no shared-condition inference",
            )
        spec["nre_sigma_max"] = float(n.nre_sigma_max)
    return n.requires_grad_(False).to(a.device)


def index_archive(a):
    root = a.brain_states
    manifest = read(root / "inputs.json") if (root / "inputs.json").is_file() else {}
    cfg = manifest.get("settings", {})
    need(
        int(cfg.get("sample", 26)) == 26 and int(cfg.get("mask", 7)) == 7,
        "Wrong state archive",
    )
    a.notes.append(f"Archive {root} settings {cfg}")
    log("Indexing recorded sigma values only", root)
    if not root.is_dir():
        a.gaps.append(f"Archive unavailable: {root}")
    if not cfg:
        a.notes.append("Legacy archive: sample and R7 not verified by inputs.json")
    entries = {}
    for src, code in zip(FAMILIES, ["E", "O"]):
        found = {}
        for folder, pattern, regex in [
            (
                root / "replay" / src,
                "level_*_inner_*.npz",
                r"level_(\d+)_inner_(\d+)\.npz",
            ),
            (root, f"state_{code}_*_*.npz", rf"state_{code}_(\d+)_(\d+)\.npz"),
        ]:
            for p in sorted(folder.glob(pattern)):
                mat = re.fullmatch(regex, p.name)
                if mat:
                    key = tuple(map(int, mat.groups()))
                    if key in found:
                        continue
                    with np.load(p, allow_pickle=False) as f:
                        if not {"state", "noisy", "sigma", "indices"} <= set(f.files):
                            continue
                        s = float(f["sigma"].item())
                    if math.isfinite(s) and s > 0:
                        found[key] = (s, p)
        entries[src] = found
    selected = []
    for src in FAMILIES:
        records = entries[src]
        picks = list(LATE[:1] if a.smoke else LATE)
        # Prefer matching actual sigma and step across sources. Never infer sigma from file names.
        other = entries[FAMILIES[1 - FAMILIES.index(src)]]
        for low, high, target in (
            [(0.3, float("inf"), 0.5)]
            if a.smoke
            else [(0.03, 0.3, 0.1), (0.3, float("inf"), 0.5)]
        ):
            eligible = [
                k for k, (s, p) in records.items() if low < s <= high and k not in LATE
            ]
            if eligible:

                def priority(k):
                    s = records[k][0]
                    return (
                        not (
                            k in other and np.isclose(other[k][0], s, rtol=1e-6, atol=0)
                        ),
                        abs(math.log(s / target)),
                        k,
                    )

                picks.append(min(eligible, key=priority))
        for k in picks:
            if k not in records:
                a.gaps.append(f"{src} missing {k[0]}:{k[1]}")
                continue
            s, p = records[k]
            selected.append((src, *k, s, p))
        if not any(row[0] == src and row[3] > 0.3 for row in selected):
            a.gaps.append(
                f"{src}: no archived σ>0.3, high-sigma comparison unavailable"
            )
        if (
            not any(row[0] == src and 0.03 < row[3] <= 0.3 for row in selected)
            and not a.smoke
        ):
            a.gaps.append(f"{src}: no archived intermediate state")
    log(
        "Actual selected states", [(m, l, i, round(s, 6)) for m, l, i, s, p in selected]
    )
    for msg in a.gaps:
        log("WARNING", msg)
    return manifest, selected


def positions(a):
    axis = torch.linspace(-1, 1, 512)
    pos = torch.stack((axis[None, :].expand(512, 512), axis[:, None].expand(512, 512)))
    file = a.brain_states / "positions.npy"
    if file.is_file():
        saved = torch.from_numpy(np.load(file, allow_pickle=False)).squeeze()
        torch.testing.assert_close(saved, pos, atol=1e-6, rtol=1e-5)
        pos = saved
    else:
        a.notes.append("Positions reconstructed from evaluator 512 XY convention")
    return pos


def prepare(a):
    roi = read(a.roi)["Brain:26"]
    for name in ("weak", "flat", "strong"):
        need(
            name in roi
            and len(roi[name]) == 2
            and all(type(t) == int and 0 <= t <= 320 for t in roi[name]),
            "Expected Brain:26 zero-based ROI top-left coordinates",
        )
    need(
        len({tuple(roi[k]) for k in ("flat", "weak", "strong")}) == 3,
        "ROIs must be distinct",
    )
    if roi["weak"] != [174, 110]:
        a.notes.append("Manual weak ROI differs from experiment04 (174,110)")
    gt = torch.load(a.val / "sample_26.pt", map_location="cpu", weights_only=False)[
        "gt"
    ].squeeze()
    need(
        gt.shape == (384, 384) and gt.is_complex() and torch.isfinite(gt).all(),
        "Invalid GT",
    )
    gt = F.pad(gt.to(torch.complex64), (64,) * 4)
    pos = positions(a)
    cases = []

    def add(info, z, eta, starts, base=None):
        x, y = roi[info["ROI_type"]]
        x += 64
        y += 64
        coords = torch.tensor(starts, dtype=torch.long)

        def tile(field):
            return a.api.tiles(
                torch.view_as_real(field).permute(2, 0, 1)[None], coords
            ).contiguous()

        halo = tile(z)
        noise = tile(eta)
        centre = a.api.inner(halo)
        need(
            halo.shape == (len(starts), 2, 78, 78) and torch.isfinite(halo).all(),
            "Invalid halo",
        )
        loc = torch.stack([pos[:, r : r + 64, c : c + 64] for r, c in starts])
        rel = [(r - y, c - x) for r, c in starts]
        crop = np.s_[y : y + 64, x : x + 64]
        item = dict(
            info=dict(
                dataset="Brain",
                sample=26,
                x=x - 64,
                y=y - 64,
                tiles=len(starts),
                grid=json.dumps(starts),
                **info,
            ),
            halo=halo,
            noise=noise,
            pos=loc,
            rel=rel,
            gt=gt[crop].clone(),
            base=None if base is None else base[crop].clone(),
        )
        torch.testing.assert_close(
            stitch(centre, rel),
            torch.view_as_real(z[crop]).permute(2, 0, 1),
            atol=0,
            rtol=0,
        )
        cases.append(item)

    for draw in range(1 if a.smoke else 4):
        seed = a.seed + draw
        eps = torch.randn((2, 512, 512), generator=torch.Generator().manual_seed(seed))
        eps = torch.complex(eps[0], eps[1])
        for s in (0.01, 0.5) if a.smoke else (0.01, 0.1, 0.3, 0.5):
            eta = s * eps
            z = gt + eta
            for name in ["weak"] if a.smoke else ["flat", "weak", "strong"]:
                x, y = roi[name]
                add(
                    dict(
                        ROI_type=name,
                        input_type="ideal",
                        state_source="GT",
                        sigma=s,
                        draw=draw + 1,
                        seed=seed,
                    ),
                    z,
                    eta,
                    [(64 + y, 64 + x)],
                )
    manifest, selected = index_archive(a)
    for src, l, h, s, p in selected:
        with np.load(p, allow_pickle=False) as f:
            for k, v in dict(sample=26, level=l, inner=h, mask=7).items():
                if k in f:
                    need(f[k].item() == v, f"{p} {k} mismatch")
            if "source" in f:
                need(str(f["source"].item()) in (src, src[0]), p)
            state, z = [torch.from_numpy(f[k].squeeze()) for k in ["state", "noisy"]]
            need(
                all(
                    t.is_complex() and t.shape == (512, 512) and torch.isfinite(t).all()
                    for t in (state, z)
                ),
                p,
            )
            eta = z - state
            need(
                0.8 < float(abs(eta).square().mean().sqrt()) / s < 1.2,
                f"{p}: injected complex noise mismatch",
            )
            idx = f["indices"]
            need(idx.shape == (49, 4) and np.array_equal(idx, idx.astype(int)), p)
            x, y = roi["weak"]
            x += 64
            y += 64
            starts = []
            cover = np.zeros((512, 512), np.uint8)
            for r, b, c, e in idx.astype(int).tolist():
                need(
                    0 <= r < b <= 512 and 0 <= c < e <= 512 and b - r == e - c == 64, p
                )
                cover[r:b, c:e] += 1
                if r < y + 64 and b > y and c < x + 64 and e > x:
                    starts.append((r, c))
            need(
                np.all(cover[64:448, 64:448] == 1)
                and cover.max() == 1
                and 1 <= len(starts) <= 4,
                p,
            )
            protocol = dict(manifest.get("settings", {}))
            if "schedule" in f and f["schedule"].size == 5:
                protocol.update(
                    zip(
                        ["steps", "inner_loops", "sigma_min", "sigma_max", "zeta"],
                        f["schedule"].flatten().tolist(),
                    )
                )
            for k in [
                "seed",
                "steps",
                "inner_loops",
                "sigma_min",
                "sigma_max",
                "zeta",
                "rho",
            ]:
                if k in f:
                    protocol[k] = f[k].item()
            source = (
                str(f["weight"].item())
                if "weight" in f
                else manifest.get("model_paths", {}).get(src, "unknown")
            )
            add(
                dict(
                    ROI_type="weak",
                    input_type="posterior",
                    state_source=src,
                    source_checkpoint=source,
                    source_hash=manifest.get("checkpoint_sha256", {}).get(
                        src, "unknown"
                    ),
                    protocol=json.dumps(protocol, sort_keys=True),
                    sigma=s,
                    level=l,
                    inner=h,
                    seed=protocol.get("seed", "unknown"),
                    state_file=str(p),
                ),
                z.cfloat(),
                eta.cfloat(),
                starts,
                state.cfloat(),
            )
    return cases


def stitch(v, rel):
    result = v.new_empty((v.shape[1], 64, 64))
    for patch, (r, c) in zip(v, rel):
        result[:, max(0, r) : min(64, r + 64), max(0, c) : min(64, c + 64)] = patch[
            :, max(0, -r) : min(64, 64 - r), max(0, -c) : min(64, 64 - c)
        ]
    return result


def ascomplex(v):
    return torch.complex(v[0], v[1])


def power(x):
    return x.abs().double().square().mean()


def cosine(x, y):
    denom = (power(x) * power(y)).sqrt()
    return torch.where(
        denom > 0, (x.to(torch.complex128).conj() * y).real.mean() / denom, torch.nan
    )


def amplitude(x, y):
    return torch.where(power(y) > 0, (power(x) / power(y)).sqrt(), torch.nan)


def metrics(y, g, z, base):
    out = dict(magnitude_MSE=power(abs(y) - abs(g)), complex_MSE=power(y - g))
    if base is not None:
        u = (y - z) / 4
        e = g - base
        out.update(
            score_direction_cosine=cosine(u, e),
            score_relative_amplitude=amplitude(u, e),
            score_RMS=power(u).sqrt(),
            score_complex_gain=2 * (u.cdouble().conj() * e).real.mean() - power(u),
            score_magnitude_gain=power(abs(base) - abs(g))
            - power(abs(base + u) - abs(g)),
        )
    return out


def stage_modules(n):
    u = n.model
    enc = [v for k, v in u.enc.items() if "_block" in k]
    dec = [v for k, v in u.dec.items() if "_block" in k]
    mid = next(v for k, v in u.dec.items() if k.endswith("_in1"))
    need(
        len(enc) == 12 and len(dec) == 15,
        "Expected 3 SongUNet resolutions, four blocks per encoder level",
    )
    return dict(Encoder=enc[3], Middle=mid, Decoder=dec[-1], F=u)


def evaluate(a, item, n, m):
    info = item["info"]
    s = info["sigma"]
    rel = item["rel"]
    halo = item["halo"].to(a.device)
    pos = item["pos"].to(a.device)
    x = a.api.inner(halo).contiguous()
    sig = torch.full((len(x),), s, dtype=torch.float32, device=a.device)
    g = item["gt"].to(a.device)
    base = None if item["base"] is None else item["base"].to(a.device)
    z = ascomplex(stitch(x, rel))
    has = m not in FAMILIES
    active = has and (m in ALL or np.float32(s) <= np.float32(n.nre_sigma_max))
    values = {}
    first = {}
    hooks = []
    neutral = False

    def before(module, args):
        v = args[0]
        if not neutral:
            first["input"] = v.clone()
            return
        # Only the last four channels at SongUNet entry are replaced. The official
        # OPANRE.forward has already applied the same halo policy and preconditioner.
        keep = v[:, :4]
        new = torch.cat([keep, torch.zeros_like(v[:, 4:])], 1)
        first["unchanged"] = (v == first["input"]).all()
        return (new, *args[1:])

    def capture(tag):
        def hook(module, args, out):
            if not neutral:
                first[tag] = out.clone()
            else:
                diff = out - first.pop(tag)
                if tag == "F":
                    diff = stitch(diff, rel)
                values[tag + "_delta_RMS"] = power(diff).sqrt()

        return hook

    def call():
        extra = dict(nre_halo=halo) if has else {}
        raw = n(x, sig, x_pos=pos, force_fp32=True, **extra)
        need(raw.shape == x.shape, "D shape")
        return ascomplex(stitch(raw, rel))

    try:
        if has:
            hooks.append(n.model.register_forward_pre_hook(before))
        if m in ALL:
            for key, block in stage_modules(n).items():
                hooks.append(block.register_forward_hook(capture(key)))
        y = call()
        values.update(metrics(y, g, z, base))
        if has:
            inp = first["input"]
            need(inp.shape == (len(x), 8, 64, 64), "NRE channels")
            cond = stitch(inp[:, 4:], rel)
            values["input_position_max_error"] = (inp[:, 2:4] - pos).abs().max()
            values["condition_RMS"] = power(cond).sqrt()
            if active:
                # Training target inner(H(eps)/norms); OPANRE sends sigma*norms*prediction.
                actual = a.api.inner(n.nre.response(item["noise"].to(a.device)))
                target = stitch(actual, rel)
                values.update(
                    target_RMS=power(target).sqrt(),
                    response_RMSE=power(cond - target).sqrt(),
                    response_NMSE=power(cond - target) / power(target),
                    response_cosine=cosine(cond, target),
                    response_amplitude_ratio=amplitude(cond, target),
                )
                values["normalized_training_MSE"] = power(
                    (cond - target) / (s * n.nre.norms[0])
                )
                # Once F4 weights match, all policies which are enabled must supply the same map.
                if "condition_ref" not in item:
                    item["condition_ref"] = cond.detach().cpu()
                else:
                    values["shared_condition_max_error"] = (
                        (item["condition_ref"].to(cond) - cond).abs().max()
                    )
            if m in ALL:
                neutral = True
                q = call()
                values.update(
                    {"neutral_" + k: v for k, v in metrics(q, g, z, base).items()}
                )
                values["D_delta_RMS"] = power(q - y).sqrt()
                values["identical_pre_hook_input"] = first["unchanged"].float()
                sd = n.sigma_data
                cout = s * sd / math.sqrt(s * s + sd**2)
                values["EDM_delta_identity_error"] = abs(
                    values["D_delta_RMS"] - math.sqrt(2) * cout * values["F_delta_RMS"]
                )
    finally:
        for hook in hooks:
            hook.remove()
    row = dict(
        info,
        model=m,
        condition_enabled=active,
        intervention="last4_zero" if m in ALL else "none",
    )
    row.update(zip(values, torch.stack(list(values.values())).cpu().tolist()))
    need(math.isfinite(row["complex_MSE"]), f"Invalid output {m}")
    if has:
        need(
            row["input_position_max_error"] == 0
            and row.get("shared_condition_max_error", 0) < 1e-6,
            "Position or condition mismatch",
        )
        need(
            row["condition_RMS"] > 0 if active else row["condition_RMS"] == 0,
            "Unexpected gate result",
        )
    if m in ALL:
        need(
            row["identical_pre_hook_input"] == 1
            and row["EDM_delta_identity_error"] < 2e-6,
            "Unexpected neutral change",
        )
    return row


def decompose(row, reference):
    # For costs the desired direction is downward. For score gains it is upward.
    for key, direction in [
        ("magnitude_MSE", -1),
        ("complex_MSE", -1),
        ("score_complex_gain", 1),
        ("score_magnitude_gain", 1),
    ]:
        if key not in row:
            continue
        normal = row[key]
        base = reference[key]
        row["baseline_" + key] = base
        total = direction * (normal - base)
        row["total_" + key] = total
        if "neutral_" + key in row:
            q = row["neutral_" + key]
            condition = direction * (normal - q)
            remaining = direction * (q - base)
            residual = total - condition - remaining
            need(
                math.isclose(total, condition + remaining, rel_tol=1e-9, abs_tol=1e-13),
                f"Decomposition failed {key}",
            )
            row.update(
                {
                    "condition_" + key: condition,
                    "remaining_" + key: remaining,
                    "identity_error_" + key: residual,
                }
            )


def subset(rows, **criteria):
    return [r for r in rows if all(r.get(k) == v for k, v in criteria.items())]


def emit(fig, a, name, title, handles):
    fig.suptitle(title, fontsize=13)
    fig.legend(
        handles=handles, loc="lower center", ncol=min(4, len(handles)), frameon=False
    )
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    fig.savefig(a.out / name, dpi=220, facecolor="white")
    plt.close(fig)


def keyline(name, color, marker="o"):
    return Line2D(
        [], [], color=color, label=name, ls="none", marker=marker, markersize=7
    )


def axes_style(ax, zero=False):
    ax.set_xscale("log")
    ax.set_xlabel("Actual σ (log scale)")
    ax.grid(alpha=0.22)
    if zero:
        ax.axhline(0, lw=0.9, color=".2")


def empty(ax):
    if not ax.collections:
        ax.text(
            0.5,
            0.5,
            "No archived states",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )


def draw(ax, rows, field, color, marker):
    if not rows:
        return
    if rows[0]["input_type"] == "ideal":
        xs = sorted({r["sigma"] for r in rows})
        ys = [np.mean([r[field] for r in rows if r["sigma"] == s]) for s in xs]
    else:
        xs = [r["sigma"] for r in rows]
        ys = [r[field] for r in rows]
    ax.scatter(
        xs,
        ys,
        marker=marker,
        s=48,
        facecolors="none",
        edgecolors=color,
        linewidths=1.45,
    )


def figures(a, rows):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    # The estimator is identical for both All models. Plot its predictions once.
    weak = subset(rows, ROI_type="weak")
    series = [
        ("GT", "#515151", "s"),
        ("E0", COLORS[ALL[0]], "o"),
        ("OPA", COLORS[ALL[1]], "^"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8))
    for ax, (metric, title) in zip(
        axes.flat,
        [
            ("response_NMSE", "Relative squared error (lower)"),
            ("response_cosine", "Direction cosine (higher)"),
            ("response_amplitude_ratio", "RMS ratio (target 1)"),
            ("response_RMSE", "Actual-scale RMSE (lower)"),
        ],
    ):
        for src, c, mk in series:
            draw(ax, subset(weak, model=ALL[0], state_source=src), metric, c, mk)
        axes_style(ax)
        ax.set_ylabel(title)
        if metric == "response_amplitude_ratio":
            ax.axhline(1, color=".4", ls="--", lw=0.8)
    emit(
        fig,
        a,
        "Fig01_NRE_condition_accuracy.png",
        "Frozen F4 vs injected noise differences | weak ROI | shared condition",
        [
            keyline("Ideal" if src == "GT" else src + " state", c, mk)
            for src, c, mk in series
        ],
    )
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, tag in zip(axes.flat, STAGES):
        for m in ALL:
            for src, _, mark in series:
                draw(
                    ax,
                    subset(weak, model=m, state_source=src),
                    tag + "_delta_RMS",
                    COLORS[m],
                    mark,
                )
        axes_style(ax)
        ax.set_title(tag)
        ax.set_ylabel("Paired RMS difference")
        ax.set_ylim(bottom=0)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(
        0.04,
        0.80,
        "Normal vs zero condition\n\nEncoder to Decoder: covering tiles\nF and D: stitched weak ROI\nD: complex RMS\n\nSensitivity alone does not\nestablish accuracy.",
        va="top",
        linespacing=1.35,
    )
    handles = [keyline(m, COLORS[m]) for m in ALL] + [
        keyline("Ideal" if src == "GT" else src + " state", ".3", mk)
        for src, _, mk in series
    ]
    emit(
        fig,
        a,
        "Fig02_NRE_condition_utilization.png",
        "All models | effect of the four NRE channels at fixed input",
        handles,
    )
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey="col", squeeze=False)
    for src, axs in zip(FAMILIES, axes):
        for ax, (key, title) in zip(
            axs,
            [
                ("magnitude_MSE", "D magnitude MSE reduction"),
                ("score_complex_gain", "Score complex gain difference"),
                ("score_magnitude_gain", "Score magnitude gain difference"),
            ],
        ):
            for m in ALL + ACTIVE:
                rr = subset(weak, model=m, state_source=src)
                for part, mark in [
                    ("condition", "o"),
                    ("total", "^"),
                    ("remaining", "s"),
                ]:
                    if m in ALL or part == "total":
                        draw(ax, rr, part + "_" + key, COLORS[m], mark)
            axes_style(ax, True)
            empty(ax)
            ax.set_title(title)
            ax.set_ylabel(src + " state | gain")
    handles = [keyline(m, COLORS[m]) for m in ALL + ACTIVE] + [
        keyline(k, ".25", v)
        for k, v in [("Condition", "o"), ("Total vs baseline", "^"), ("Remaining", "s")]
    ]
    emit(
        fig,
        a,
        "Fig03_NRE_posterior_gain.png",
        "Fixed posterior states | positive = improvement | Active: total only | no DC",
        handles,
    )


def main():
    a = parse()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    check_code(a)
    specs = resolve(a)
    cases = prepare(a)
    log(
        "Paired cases",
        len(cases),
        "patch forwards",
        8 * sum(len(it["rel"]) for it in cases),
        "device",
        a.device,
    )
    rows = []
    refs = {}
    digest = None
    with torch.inference_mode():
        for m in MODELS:
            spec = specs[m]
            n = load(a, m, spec, digest)
            if m not in FAMILIES:
                digest = spec["frozen_sha256"]
            for i, item in enumerate(cases):
                row = evaluate(a, item, n, m)
                family = m.split("-")[0]
                row.update(
                    spec,
                    case_id=i,
                    baseline_model=family,
                    opa_strength="unverified",
                    family_baseline_hash=specs[family]["baseline_sha256"],
                )
                if m in FAMILIES:
                    refs[m, i] = row
                else:
                    decompose(row, refs[family, i])
                rows.append(row)
            del n
            log(m, "complete", len(cases))
    # Verify state provenance after all baseline hashes exist.
    for row in rows:
        if row["input_type"] == "posterior":
            source_hash = row.get("source_hash", "unknown")
            row["matches_state_generator"] = (
                source_hash
                == specs[row["state_source"]]["baseline_sha256"]
                if source_hash != "unknown"
                else "unknown"
            )

    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "Table_NRE_diagnostics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)
    figures(a, rows)
    summary = [
        "Brain 26 R7 | "
        + ("SMOKE" if a.smoke else "FULL SETTINGS")
        + " | "
        + ("PARTIAL ARCHIVE" if a.gaps else "requested coverage available"),
        *a.gaps,
        *a.notes,
        f"Frozen F4 identical across four EMA state_dicts: {digest}",
        "Ideal: independent N(0,1) per real component. Replay: noisy-state, complex DPS injection; same sigma need not imply the same component energy.",
        "F4 target: signed central x/y differences of injected noise only. Gate-off Active accuracy omitted.",
        "Total = condition + remaining. Costs use reduction, scores use gain increase. Zero condition may be out of distribution. Remaining is not backbone degradation.",
        "Fixed-state one-step differences do not establish final reconstruction PSNR or a causal OPA interaction.",
        "Weak posterior | source step sigma model | magnitude MSE reduction (condition, total, remaining) | score complex condition",
    ]
    for r in rows:
        if r["model"] in ALL and r["input_type"] == "posterior":
            summary.append(
                f"{r['state_source']} {r['level']}:{r['inner']} {r['sigma']:.6g} {r['model']} {r['condition_magnitude_MSE']:+.4g} {r['total_magnitude_MSE']:+.4g} {r['remaining_magnitude_MSE']:+.4g} {r['condition_score_complex_gain']:+.4g}"
            )
    for m in ALL + ACTIVE:
        part = subset(rows, model=m, input_type="ideal", ROI_type="weak")
        by_sigma = []
        for level in sorted({r["sigma"] for r in part}):
            group = subset(part, sigma=level)
            by_sigma.append(
                f"{level:g}={np.mean([r['total_magnitude_MSE'] for r in group]):+.4g}"
            )
        summary.append(
            f"Ideal weak {m} total magnitude gain by sigma: " + ", ".join(by_sigma)
        )
    summary.append(f"{len(rows)} rows, {time.perf_counter() - START:.1f}s")
    if a.device.startswith("cuda"):
        summary.append(
            f"Peak allocated {torch.cuda.max_memory_allocated(a.device) / 2**30:.3f} GiB"
        )
    (a.out / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    log("Saved", a.out, *a.gaps)


if __name__ == "__main__":
    main()
