"""Independent Knee metrics on saved ACS99 arrays. No BART, model or GPU needed."""

import argparse, csv, hashlib, json, os, time, uuid
from pathlib import Path
import numpy as np
import skimage
from skimage.metrics import structural_similarity

VAL = Path("/mnt/SSD2/wsy/knee_multicoil/fastmri_3T_eval/val_knee/32dB")
HASH = {
    4: "fa62cdc83ece586359baa619f7fcdbea2cf11d50f9ec1a890c94cee8678d4658",
    7: "467d28a8b08d38d5e8f12aeabd6b4b2aa8d829520ead8a69d810b2867b71f847",
}
REGIONS = ("full384", "center320")
KEYS = ("psnr", "ssim", "nrmse")
PROTOCOL = dict(
    version=1,
    regions=["384", "32:352,32:352 copy"],
    scale="abs ACS99 as stored, no rescaling",
    range="regional GT max-min",
    ssim="skimage defaults",
    skimage=skimage.__version__,
    nrmse="L2 error / L2 GT",
    ddof=0,
    zf="MRI_utils.adjoint(mask * fftmod(ksp))",
    perfect="PSNR +inf reported separately from finite statistics",
)


def check(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(p, x):
    p.write_text(
        json.dumps(x, indent=2, allow_nan=False, default=str, ensure_ascii=False),
        encoding="utf8",
    )


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def table(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(p, rows):
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def reserve(path, kind, overwrite=False, dry=False):
    check(not path.is_symlink(), path)
    if path.exists():
        check(
            overwrite
            and (path / ".knee-output").is_file()
            and (path / ".knee-output").read_text() == kind,
            f"Output exists: {path}. Choose a fresh name.",
        )
        if not dry:
            path.rename(path.with_name(path.name + ".backup-" + uuid.uuid4().hex))
    if not dry:
        path.mkdir(parents=True, exist_ok=False)
        (path / ".knee-output").write_text(kind)


def protect(out, *inputs):
    for src in inputs:
        x, y = out.resolve(), src.resolve()
        check(
            x != y and x not in y.parents and y not in x.parents,
            "Output overlaps input",
        )


def cohort(val, ids):
    rows = table(val / "manifest_knee35.csv")
    by = {
        int(x["new_sample_id"]): dict(
            sample_id=int(x["new_sample_id"]),
            original_sample_id=int(x["original_sample_id"]),
            source_filename=x["source_filename"],
        )
        for x in rows
    }
    check(
        len(rows) == 35
        and set(by) == set(range(35))
        and {x["original_sample_id"] for x in by.values()} == set(range(37)) - {9, 31}
        and len({r["source_filename"] for r in rows}) == 35,
        "Manifest mismatch",
    )
    ids = list(range(35)) if ids is None else ids
    check(
        ids and len(set(ids)) == len(ids) and set(ids) <= by.keys(),
        "Invalid formal sample IDs",
    )
    return [by[i] for i in sorted(ids)]


def mask_hash(m, r):
    a = np.asarray(m)
    check(
        a.shape == (1, 384, 384) and a.dtype == np.float64 and np.isin(a, [0, 1]).all(),
        f"R{r} mask type",
    )
    a = a.squeeze().astype(np.uint8)
    digest = hashlib.sha256(a.tobytes()).hexdigest()
    check(
        np.all(a == a[:1])
        and a[:, 180:204].all()
        and a[0].sum() == 384 // r
        and digest == HASH[r],
        f"R{r} hash/ACS",
    )
    return digest


def sample(val, i):
    import torch

    d = torch.load(val / f"sample_{i}.pt", map_location="cpu", weights_only=False)
    for key in ["gt", "ksp", "s_map"]:
        t = d[key]
        check(
            t.dtype == torch.complex64
            and tuple(t.shape) == ((384, 384) if key == "gt" else (15, 384, 384))
            and np.isfinite(t.numpy()).all(),
            key,
        )
    n = float(d["norm_consts_99"])
    check(np.isfinite(n) and n > 0, "ACS99")
    for r in HASH:
        mask_hash(d[f"mask_{r}"].numpy(), r)
    return d


def cpu_zf(d, r):
    from inverse_operators import MRI_utils, fftmod

    mask = d[f"mask_{r}"][None]
    op = MRI_utils(mask=mask, maps=fftmod(d["s_map"].clone())[None])
    return op.adjoint(mask * fftmod(d["ksp"].clone())[None]).numpy()


def mag(a):
    a = np.asarray(a)
    check(
        a.shape in [(384, 384), (1, 384, 384), (1, 1, 384, 384)]
        and a.dtype.kind in "fciu"
        and np.isfinite(a).all(),
        "Expected finite 384x384 image",
    )
    a = np.abs(a.squeeze().astype(np.complex128 if np.iscomplexobj(a) else np.float64))
    check(np.isfinite(a).all(), "Invalid magnitude")
    return a


def crop(a, region):
    check(region in REGIONS, region)
    return a.copy() if region == "full384" else a[32:352, 32:352].copy()


def metrics(g, x):
    dr = float(np.ptp(g))
    check(dr > 0 and np.isfinite(dr), "Invalid GT dynamic range")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        err = g - x
        mse = np.mean(err**2)
        psnr = float(20 * np.log10(dr / np.sqrt(mse))) if mse else float("inf")
        s = float(structural_similarity(g, x, data_range=dr))
        n = float(np.linalg.norm(err) / np.linalg.norm(g))
    check(
        np.isfinite([s, n]).all() and (np.isfinite(psnr) or np.array_equal(g, x)),
        "Invalid metrics",
    )
    return dict(psnr=psnr, ssim=s, nrmse=n)


def evaluate(g, x):
    g, x = mag(g), mag(x)
    return {
        f"{key}_{region}": v
        for region in REGIONS
        for key, v in metrics(crop(g, region), crop(x, region)).items()
    }


def stats(values):
    a = np.asarray(values, float)
    b = a[np.isfinite(a)]
    return dict(
        n=len(a),
        finite_n=len(b),
        positive_inf=int(np.isposinf(a).sum()),
        negative_inf=int(np.isneginf(a).sum()),
        **{
            key: float(fun(b)) if len(b) else None
            for key, fun in [
                ("mean", np.mean),
                ("std", np.std),
                ("min", np.min),
                ("max", np.max),
            ]
        },
    )


def plot(out, row, images):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for region in REGIONS:
        group = [(s, crop(mag(a), region)) for s, a in images]
        g = group[0][1]
        vmax = g.max()
        emax = max(max(abs(a - g).max() for _, a in group), 1e-12)
        fig, axes = plt.subplots(2, len(group), figsize=(4 * len(group), 8.3))
        for j, (label, a) in enumerate(group):
            axes[0, j].imshow(
                a, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest"
            )
            if j:
                z = metrics(g, a)
                label += "\n{psnr:.3f} dB | {ssim:.5f} | {nrmse:.5f}".format(**z)
                axes[1, j].imshow(
                    abs(a - g),
                    cmap="inferno",
                    vmin=0,
                    vmax=emax,
                    interpolation="nearest",
                )
            axes[0, j].set_title(label, fontsize=10)
        for ax in axes.flat:
            ax.axis("off")
        axes[1, 0].text(
            0.03,
            0.5,
            f"PSNR | SSIM | NRMSE\nGray 0 – {vmax:.4g}\nAbsolute error 0 – {emax:.4g}",
            transform=axes[1, 0].transAxes,
        )
        fig.suptitle(
            "Knee {sample_id}   |   Original {original_sample_id}   |   R{mask}   |   ".format(
                **row
            )
            + region
        )
        fig.tight_layout()
        folder = out / "comp_plots" / region
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / f"sample_{row['sample_id']}.png", dpi=145)
        plt.close(fig)


def score(meta, model, r, g, z, x, seconds=""):
    return dict(
        **meta,
        model=model,
        mask=r,
        **evaluate(g, x),
        **{"zf_" + k: v for k, v in evaluate(g, z).items()},
        recon_time_s=seconds,
    )


def report(out, rows):
    dest = out / "metrics"
    dest.mkdir(exist_ok=True)
    ids = {v["sample_id"] for v in rows}
    check(rows and len(ids) == len(rows), "Empty or duplicate rows")
    for region in ("", *REGIONS):
        suffix = "_" + region if region else ""
        fields = [k for k in rows[0] if k.endswith(REGIONS) and k.endswith(suffix)]
        write(
            dest / f"per_image{suffix}.csv",
            [
                {k: v for k, v in row.items() if not k.endswith(REGIONS) or k in fields}
                for row in rows
            ],
        )
        dump(
            dest / f"summary{suffix}.json",
            dict(
                protocol=PROTOCOL,
                n=len(ids),
                complete35=ids == set(range(35)),
                missing=sorted(set(range(35)) - ids),
                metrics={k: stats([r[k] for r in rows]) for k in fields},
            ),
        )


def array(folder, i):
    return np.load(folder / f"recon_patch_{i}.npy", allow_pickle=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val-dir", type=Path, default=VAL)
    p.add_argument("--recon-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--sample-indices", type=int, nargs="+")
    p.add_argument("--mask-select", type=int, choices=(4, 7), required=True)
    p.add_argument("--model-name", default="External")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    rows = cohort(a.val_dir, a.sample_indices)
    protect(a.output_dir, a.val_dir, a.recon_dir)
    cfg = a.recon_dir.parent.parent / "run_config.json"
    times = {}
    if cfg.exists():
        c = read(cfg)
        check(
            c["mask"] == a.mask_select
            and c["manifest_sha256"] == sha(a.val_dir / "manifest_knee35.csv"),
            "Run metadata mismatch",
        )
        a.model_name = c["model"]
        times = {
            int(x["sample_id"]): x["recon_time_s"]
            for x in table(cfg.parent / "timing.csv")
        }
    reserve(a.output_dir, "offline", a.overwrite)
    result = []
    for meta in rows:
        i = meta["sample_id"]
        d = sample(a.val_dir, i)
        if cfg.exists():
            check(
                c["data_hashes"][str(i)] == sha(a.val_dir / f"sample_{i}.pt"),
                "Changed sample",
            )
        g = d["gt"].numpy()
        x = array(a.recon_dir, i)
        z = cpu_zf(d, a.mask_select)
        row = score(meta, a.model_name, a.mask_select, g, z, x, times.get(i, ""))
        result.append(row)
        plot(a.output_dir, row, [("GT", g), ("ZF", z), (a.model_name, x)])
    report(a.output_dir, result)


if __name__ == "__main__":
    main()
