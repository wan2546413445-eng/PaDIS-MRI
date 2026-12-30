# ---------------------------------------------------------------
# Modified from:
# https://github.com/jasonhu4/PaDIS/blob/main/train.py
#
# The license for the original version of this file can be
# found here: https://github.com/jasonhu4/PaDIS/blob/main/LICENSE.
# ---------------------------------------------------------------

"""Train diffusion-based generative model using the techniques described in the
paper "Elucidating the Design Space of Diffusion-Based Generative Models"."""

import os
import sys
import re
import json
import click
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
import dnnlib

from torch_utils import distributed as dist
import math
from pathlib import Path

import warnings

warnings.filterwarnings('ignore',
                        'Grad strides do not match bucket view strides')  # False warning printed by PyTorch 1.12.


# ----------------------------------------------------------------------------
def check_resume(state, config):
    """Compare the serialized effective config, including data, beta and optimizer."""
    state = Path(state)
    match = re.fullmatch(r'training-state-([0-9]{6})[.]pt', state.name)
    if not match:
        raise click.UsageError('Expected training-state-XXXXXX.pt')
    step = int(match[1])
    ema = state.with_name(f'network-snapshot-{match[1]}.pkl')
    for path in (state, ema):
        if not path.is_file() or not path.stat().st_size:
            raise click.UsageError(f'Missing or empty file: {path}')
    try:
        old = json.loads((state.parent / 'training_options.json').read_text())
    except (OSError, ValueError) as exc:
        raise click.UsageError(f'Cannot read previous configuration: {exc}') from exc
    if not (isinstance(old, dict) and isinstance(old.get('total_kimg'), int)
            and 0 < step <= old['total_kimg'] <= 5000 and step < config.total_kimg == 5000):
        raise click.UsageError('Invalid MPDS checkpoint step or target')
    ignore = {'run_dir', 'total_kimg', 'resume_pkl', 'resume_state_dump', 'resume_kimg'}
    current = json.loads(json.dumps(config))
    diff = sorted(k for k in (old.keys() | current.keys()) - ignore
                  if k not in old or k not in current or old[k] != current[k])
    if diff:
        raise click.UsageError('Incompatible MPDS configuration: ' + ', '.join(diff))
    config.update(resume_pkl=str(ema), resume_kimg=step, resume_state_dump=str(state))


@click.command()
@click.option('--mpds-beta', type=float, default=0.5, show_default=True)
@click.option('--outdir', required=True, type=click.Path())
@click.option('--data', required=True, type=click.Path())
@click.option('--duration', type=float, default=5.0, show_default=True, help='Total Mimg')
@click.option('--resume', type=click.Path(dir_okay=False))
@click.option('--dry-run', is_flag=True)
def main(outdir, data, duration, resume, dry_run, mpds_beta):
    """Train the fixed CoDiP configuration with mean-prediction supervision."""
    if not math.isfinite(mpds_beta) or mpds_beta < 0:
        raise click.BadParameter('must be finite and nonnegative', param_hint='--mpds-beta')
    if not 0.001 <= duration <= 5 or (resume is not None and duration != 5):
        raise click.UsageError('Use 0.001..5 Mimg for train and exactly 5 for resume')
    if not dry_run and not (Path(data) / 'noisy.pt').is_file():
        raise click.UsageError('Missing noisy.pt in the data directory')

    # train_overlap.py, restricted to the run_bss_lsc_opa.sh training branch.
    c = dnnlib.EasyDict()
    c.dataset_kwargs = dnnlib.EasyDict(class_name='training.dataset.ImageFolderDatasetX',
                                       path=data, use_labels=False, xflip=False, cache=True)
    c.data_loader_kwargs = dnnlib.EasyDict(pin_memory=True, num_workers=4, prefetch_factor=2)
    c.network_kwargs = dnnlib.EasyDict(
        class_name='training.networks.Patch_EDMPrecond', model_type='SongUNet',
        embedding_type='positional', encoder_type='standard', decoder_type='standard',
        channel_mult_noise=1, resample_filter=[1, 1], model_channels=128,
        channel_mult=[2, 2, 2], hash_channels=1, sigma_data=0.5, lsc_branches=3,
        balanced_lsc=True, lsc_scale_shift=True, dropout=0.05, use_fp16=False)
    c.loss_kwargs = dnnlib.EasyDict(
        class_name='training.patch_mpds_loss.MPDS_EDMLoss', mpds_beta=mpds_beta,
        P_mean=-1.2, P_std=1.2, sigma_data=0.5, lambda_overlap=1.25,
        active_patch_size=64, noise_mode='independent', alignment_mode='symmetric',
        pair_geometry='identical', spatial_weight_mode='uniform',
        consistency_weight='uniform', global_conditioning=False)
    c.optimizer_kwargs = dnnlib.EasyDict(class_name='torch.optim.Adam', lr=1e-4,
                                         betas=[0.9, 0.999], eps=1e-8)
    c.update(real_p=0.5, train_on_latents=False, progressive=False, padding=True,
             four_channels=1, hash_channels=1, pad_width=64,
             patch_list=[16, 32, 64], patch_probs=[0.2, 0.3, 0.5])
    c.update(total_kimg=int(round(duration * 1000, 9)), ema_halflife_kimg=500,
             batch_size=4, batch_gpu=1, loss_scaling=1.0, cudnn_benchmark=True,
             kimg_per_tick=10, snapshot_ticks=50, state_dump_ticks=50, seed=123)
    if resume is not None:
        check_resume(resume, c)
    if not dry_run:
        torch.multiprocessing.set_start_method('spawn')
        from training import training_loop
        dist.init()
    beta_tag = str(mpds_beta).replace('.', 'p')
    desc = f'CoDiP_MPDS_lam1p25_beta{beta_tag}_{c.total_kimg}kimg'
    outdir = os.path.join(outdir, desc)
    # Pick output directory.
    if dist.get_rank() != 0:
        c.run_dir = None
    else:
        prev_run_dirs = []
        if os.path.isdir(outdir):
            prev_run_dirs = [x for x in os.listdir(outdir) if os.path.isdir(os.path.join(outdir, x))]
        prev_run_ids = [re.match(r'^\d+', x) for x in prev_run_dirs]
        prev_run_ids = [int(x.group()) for x in prev_run_ids if x is not None]
        cur_run_id = max(prev_run_ids, default=-1) + 1
        c.run_dir = os.path.join(outdir, f'{cur_run_id:05d}-{desc}')
        assert not os.path.exists(c.run_dir)

    # Print options.
    dist.print0()
    dist.print0('Training options:')
    dist.print0(json.dumps(c, indent=2))
    dist.print0()
    dist.print0(f'Output directory:        {c.run_dir}')
    # Dry run?
    if dry_run:
        dist.print0('Dry run; exiting.')
        return

    # Create output directory.
    dist.print0('Creating output directory...')
    if dist.get_rank() == 0:
        os.makedirs(c.run_dir, exist_ok=False)
        with open(os.path.join(c.run_dir, 'training_options.json'), 'wt') as f:
            json.dump(c, f, indent=2)
        dnnlib.util.Logger(file_name=os.path.join(c.run_dir, 'log.txt'), file_mode='a', should_flush=True)

    # Train.
    training_loop.training_loop(**c)


# ----------------------------------------------------------------------------

if __name__ == "__main__":
    main()

# ----------------------------------------------------------------------------
