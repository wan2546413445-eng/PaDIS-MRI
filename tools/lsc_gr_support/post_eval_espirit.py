"""Archived PaDIS ESPIRiT evaluator for installations missing eval/post_eval_espirit.py."""
import os
import re
import json
import numpy as np
import torch
import random
import sigpy as sp
from pathlib import Path
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
from typing import Optional, List, Tuple, Dict, Union



torch.manual_seed(123)
np.random.seed(123)

def fftmod(x: torch.Tensor) -> torch.Tensor:
    x[...,::2,:] *= -1
    x[...,:,::2] *= -1
    return x

def _to_mag_np(x):
    if isinstance(x, np.ndarray):
        arr = x
    else:
        x = x.detach().cpu()
        arr = x.numpy()
    arr = np.squeeze(arr)
    if np.iscomplexobj(arr):
        arr = np.abs(arr)
    else:
        arr = np.abs(arr)
    if arr.ndim > 2:
        arr = np.squeeze(arr)
    if arr.ndim != 2:
        arr = arr[..., -2:, :].squeeze()
    return arr.astype(np.float64, copy=False)

def _nrmse_np(gt: np.ndarray, x: np.ndarray) -> float:
    return np.linalg.norm(gt - x) / np.linalg.norm(gt)

def _psnr_np(gt, x, data_range):
    mse = np.mean((gt - x) ** 2)

    if not np.isfinite(mse):
        return float('nan')

    if mse == 0:
        return float('inf')

    return 20 * np.log10(data_range / np.sqrt(mse))
_ESPIRIT_ECALIB = "ecalib -r16 -A -m1"
_ESPIRIT_RSS = "rss 8"
_ERROR_VMAX = 0.1


def _espirit_foreground_mask(ksp: np.ndarray, sample_path: Path) -> np.ndarray:
    from dnnlib.util import configure_bart

    try:
        os.environ["BART_TOOLBOX_PATH"] = configure_bart()
        from bart import bart

        # BART uses centered k-space and coil dimension 3.
        bart_ksp = ksp.transpose(1, 2, 0)[:, :, None, :]
        sensitivities = bart(1, _ESPIRIT_ECALIB, bart_ksp)
        if sensitivities is None:
            raise RuntimeError(f"{_ESPIRIT_ECALIB}: {getattr(bart, 'stderr', '') or 'no output'}")
        rss = bart(1, _ESPIRIT_RSS, sensitivities)
        if rss is None:
            raise RuntimeError(f"{_ESPIRIT_RSS}: {getattr(bart, 'stderr', '') or 'no output'}")
    except Exception as exc:
        raise RuntimeError(f"BART ESPIRiT foreground failed for {sample_path}: {exc}") from exc

    foreground = np.asarray(rss).squeeze().real
    if (foreground.shape != ksp.shape[-2:] or not np.isfinite(foreground).all()
            or np.any(foreground < 0) or not np.any(foreground > 0)):
        raise RuntimeError(f"BART returned an invalid ESPIRiT foreground mask for {sample_path}.")
    return foreground


def post_eval_normalize(
    recon_dir: str,
    val_dir: str,
    plot_dir: str,
    json_basename: str = "results",
    mask_select: Optional[int] = None,
) -> Dict:
    """
    Normalize reconstructions by the full k-space ACS scale and report full-image
    and ESPIRiT-weighted PSNR/SSIM/NRMSE, plots and results JSON.

    Args:
        recon_dir: path to npy recon files (e.g., save_dir/evaluate/recons/)
        val_dir:   path to .pt validation samples (same as --val_dir)
        plot_dir:  where to save PNGs (e.g., save_dir/new_plots/)
        json_basename: basename for the output json file ('.json' will be appended if missing)
        mask_select: restrict files by mask id when pattern contains 'mask{mask}_idx.npy'

    Returns:
        results dict with per_image metrics and summary stats.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recon_dir = Path(recon_dir)
    val_dir = Path(val_dir)
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    json_path = plot_dir / (json_basename if json_basename.endswith(".json") else f"{json_basename}.json")

    mask_pattern = f"recon_admm_mask{mask_select}_*.npy" if mask_select is not None else "recon_admm_mask*_*.npy"
    patterns = [
        mask_pattern,
        "recon_admm_*.npy",
        "recon_patch_*.npy",
        "recon_whole_*.npy",
        "recon_*.npy",
    ]
    recon_files: List[Path] = []
    pattern_used = None
    for pat in patterns:
        files = sorted(recon_dir.glob(pat))
        if files:
            recon_files = files
            pattern_used = pat
            print(f"[post_eval_normalize] Found {len(recon_files)} files via '{pat}'")
            break
    if not recon_files:
        print(f"[post_eval_normalize] No reconstruction files in {recon_dir}. Tried: {patterns}")
        return {"per_image": {}, "summary": {}}

    if "admm_mask" in (pattern_used or ""):
        regex = r'^recon_admm_mask(?P<mask>\d+)_(?P<idx>\d+)\.npy$'
    elif "admm" in (pattern_used or ""):
        regex = r'^recon_admm_(?P<idx>\d+)\.npy$'
    elif "patch" in (pattern_used or ""):
        regex = r'^recon_patch_(?P<idx>\d+)\.npy$'
    elif "whole" in (pattern_used or ""):
        regex = r'^recon_whole_(?P<idx>\d+)\.npy$'
    else:
        regex = r'^recon_(?P<idx>\d+)\.npy$'

    def normalization_const_from_ksp(fs_ksp: torch.Tensor) -> float:
        """Calculate normalization constant from fully-sampled k-space via ACS."""
        ksp_numpy = fs_ksp.squeeze(0).cpu().numpy()  # [Nc,H,W]
        ACS_size = 24
        num_coils, H, W = ksp_numpy.shape
        ksp_acs_only = sp.resize(sp.resize(ksp_numpy, (num_coils, ACS_size, ACS_size)), ksp_numpy.shape)
        ACS_img = sp.rss(sp.ifft(ksp_acs_only, axes=(-2, -1)), axes=(0,))
        return float(np.percentile(np.abs(ACS_img), 99))

    individual_dir = plot_dir / "individual"
    individual_dir.mkdir(exist_ok=True)
    results: Dict = {
        "per_image": {},
        "metric_protocol": {
            "full_image": {
                "description": "Existing PaDIS-MRI full-image metrics on ACS-99-normalized magnitudes",
                "data_range": "max(gt_norm) - min(gt_norm) over the full image",
            },
            "espirit_masked": {
                "description": "Ordinary full-array metrics on gt_norm * mask and recon_norm * mask",
                "mask_source": "Full centered multi-coil ksp from sample_*.pt",
                "mask_commands": [
                    f"bart {_ESPIRIT_ECALIB} kspace sensitivities",
                    f"bart {_ESPIRIT_RSS} sensitivities foreground_mask",
                ],
                "mask_weights": "Unmodified soft ESPIRiT imaging support with BART default crop",
                "data_range": "max(gt_norm * mask) - min(gt_norm * mask) over the full masked image",
                "support_fraction": "fraction of pixels with mask weight > 0",
                "weight_mean": "mean of the mask weights over the full image",
            },
            "error_display_range": [0.0, _ERROR_VMAX],
        },
    }
    epsilon = 1e-9

    for rf in recon_files:
        m = re.fullmatch(regex, rf.name)
        if not m:
            print(f"[post_eval_normalize] Skip unexpected filename: {rf.name}")
            continue

        if "mask" in m.groupdict():
            file_mask = int(m.group("mask"))
            if mask_select is not None and file_mask != mask_select:
                continue

        sample_idx = int(m.group("idx"))

        try:
            recon = torch.from_numpy(np.load(rf)[None, ...]).to(device)  # [1,H,W]
            sample_pt = val_dir / f"sample_{sample_idx}.pt"
            data = torch.load(sample_pt, map_location="cpu", weights_only=False)

            gt = data['gt'][None, None, ...].to(device)              # [1,1,H,W] complex
            ksp = data['ksp']

        except FileNotFoundError:
            print(f"[post_eval_normalize] Missing GT sample for idx {sample_idx}; skipping.")
            continue
        except KeyError as e:
            print(f"[post_eval_normalize] Missing key {e} for idx {sample_idx}; skipping.")
            continue

        foreground = _espirit_foreground_mask(ksp.numpy(), sample_pt)
        fs_ksp = fftmod(ksp)[None, ...]
        norm_val = normalization_const_from_ksp(fs_ksp)
        gt_norm = torch.abs(gt) / (norm_val + epsilon)
        recon_norm = torch.abs(recon) / (norm_val + epsilon)

        gt2 = gt_norm.squeeze().detach().cpu().numpy()
        rc2 = recon_norm.squeeze().detach().cpu().numpy()
        data_range = float(gt2.max() - gt2.min()) if gt2.size > 0 else 1.0

        # Metrics
        m_nrmse = _nrmse_np(gt2, rc2)
        m_psnr = _psnr_np(gt2, rc2, data_range=data_range)
        from skimage.metrics import structural_similarity as _ssim
        m_ssim = float(_ssim(gt2, rc2, data_range=data_range))

        gt_espirit = gt2 * foreground
        recon_espirit = rc2 * foreground
        masked_range = float(gt_espirit.max() - gt_espirit.min())
        espirit_psnr = _psnr_np(gt_espirit, recon_espirit, data_range=masked_range)
        espirit_ssim = float(_ssim(gt_espirit, recon_espirit, data_range=masked_range))
        espirit_nrmse = _nrmse_np(gt_espirit, recon_espirit)
        results["per_image"][str(sample_idx)] = {
            "psnr": m_psnr, "ssim": m_ssim, "nrmse": m_nrmse,
            "espirit_masked_psnr": espirit_psnr,
            "espirit_masked_ssim": espirit_ssim,
            "espirit_masked_nrmse": espirit_nrmse,
            "espirit_mask_support_fraction": float(np.mean(foreground > 0)),
            "espirit_mask_weight_mean": float(np.mean(foreground)),
        }

        vmax = np.percentile(gt2, 99.5) if np.isfinite(gt2).all() else gt2.max()
        fig, axes = plt.subplots(1, 2, figsize=(12, 7))
        for ax, image, title in zip(axes, (gt2, rc2), ("Ground Truth", "Reconstruction")):
            ax.imshow(image, cmap="gray", vmin=0, vmax=vmax, origin="upper")
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(
            f"Sample {sample_idx}\n"
            f"Full image | PSNR {m_psnr:.2f} dB / SSIM {m_ssim:.4f} / NRMSE {m_nrmse:.4f}\n"
            f"ESPIRiT-masked | PSNR {espirit_psnr:.2f} dB / SSIM {espirit_ssim:.4f} / NRMSE {espirit_nrmse:.4f}",
            fontsize=13,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.89))
        fig.savefig(plot_dir / f"comparison_sample_{sample_idx}.png")
        plt.close(fig)

        images = (
            ("gt", gt2, "gray", vmax),
            ("recon", rc2, "gray", vmax),
            ("error", np.abs(rc2 - gt2), "viridis", _ERROR_VMAX),
            ("espirit_mask", foreground, "gray", 1.0),
            ("recon_espirit_masked", recon_espirit, "gray", vmax),
            ("error_espirit_masked", np.abs(recon_espirit - gt_espirit), "viridis", _ERROR_VMAX),
        )
        for name, image, cmap, display_max in images:
            plt.imsave(individual_dir / f"{name}_sample_{sample_idx}.png", image,
                       cmap=cmap, vmin=0, vmax=display_max, origin="upper")
        np.save(individual_dir / f"espirit_mask_sample_{sample_idx}.npy", foreground)

    rows = list(results["per_image"].values())
    if rows:
        summary = results["summary"] = {}
        for key in rows[0]:
            values = [row[key] for row in rows]
            summary[f"{key}_mean"] = float(np.mean(values))
            summary[f"{key}_std"] = float(np.std(values))

    with open(json_path, "w") as f:
        json.dump(
            results,
            f,
            indent=2,
            default=lambda x: float(x)
        )

    print(f"[post_eval_normalize] Metrics → {json_path}")
    print(f"[post_eval_normalize] Plots   → {plot_dir}")

    if "summary" in results:
        s = results["summary"]
        print(f"[post_eval_normalize] PSNR  {s['psnr_mean']:.2f} ± {s['psnr_std']:.2f} dB")
        print(f"[post_eval_normalize] SSIM  {s['ssim_mean']:.4f} ± {s['ssim_std']:.4f}")
        print(f"[post_eval_normalize] NRMSE {s['nrmse_mean']:.4f} ± {s['nrmse_std']:.4f}")

    return results

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Evaluate existing PaDIS-MRI reconstruction files.")
    parser.add_argument("--recon-dir", required=True)
    parser.add_argument("--val-dir", required=True)
    parser.add_argument("--plot-dir", required=True)
    parser.add_argument("--mask-select", type=int, default=7)
    parser.add_argument("--json-basename", default="results")
    args = parser.parse_args()

    post_eval_normalize(**vars(args))


if __name__ == "__main__":
    main()
