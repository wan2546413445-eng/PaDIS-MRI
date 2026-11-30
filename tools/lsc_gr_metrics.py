"""Append existing ESPIRiT scores to per_image.csv and export magnitude errors."""
import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import torch


def collect(group, val):
    target = group/'per_image.csv'
    with target.open() as src:
        rows = list(csv.DictReader(src))
    for row in rows:
        index = row['sample']
        ev = group/f'sample_{index}'/'evaluate'
        fg = json.loads((ev/'comp_plots_espirit/results.json').read_text())['per_image'][index]
        for metric in ('psnr','ssim','nrmse'):
            row['fg_'+metric] = fg['espirit_masked_'+metric]
        rec = np.abs(np.load(ev/'recons'/f'recon_patch_{index}.npy').squeeze())
        gt = torch.load(val/f'sample_{index}.pt',map_location='cpu',weights_only=False)['gt'].abs().squeeze().numpy()
        if rec.shape != gt.shape:
            raise ValueError(f'Misaligned reconstruction and GT for sample {index}')
        error = np.abs(rec-gt) / max(float(gt.max()), 1e-12)
        plt.imsave(ev/'comp_plots'/f'residual_sample_{index}.png',error,cmap='magma',vmin=0,vmax=.1)
    with tempfile.NamedTemporaryFile(mode='w', newline='',dir=group,delete=False) as dst:
        writer = csv.DictWriter(dst,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(dst.name,target)
    print(target.read_text(),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('group',type=Path)
    p.add_argument('val',type=Path)
    a = p.parse_args()
    collect(a.group,a.val)
