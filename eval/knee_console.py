"""Compact terminal presentation for Knee runners. No numerical operations."""
from pathlib import Path


def sample_checked(row, data, mask):
    i = row['sample_id']
    print(f"[Data OK] sample_{i:02d} | original={row['original_sample_id']} | {row['source_filename']} | "
          f"{data['ksp'].shape[0]} coils | {data['gt'].shape[-2]}x{data['gt'].shape[-1]} | R{mask}", flush=True)


def run_header(out, cfg, ck, dry_run=False):
    p = cfg['posterior']
    ids = [r['sample_id'] for r in cfg['rows']]
    samples = ', '.join(str(i) for i in ids) if len(ids) <= 10 else f"{len(ids)} selected (see run_config.json)"
    print('\n' + '=' * 66)
    print(f"Knee | {cfg['model']} | R{cfg['mask']} | {'DRY RUN' if dry_run else 'RECONSTRUCTION'}")
    print('-' * 66)
    print(f"Samples     : {samples}")
    print(f"Posterior   : {p['posterior'].upper()} {p['num_steps']} x {p['inner_loops']} = {p['updates']} updates")
    print(f"Sigma       : {p['sigma_max']:g} -> {p['sigma_min']:g} | rho={p['rho']:g}")
    print(f"DC / Seed   : zeta={p['zeta']:g} | seed={p['seed']}")
    print(f"GPU visible : {cfg.get('visible') or 'default'}")
    if p.get('patch_size') is not None:
        print(f"Patch       : {p['patch_size']} | pad={p['pad']} | batch={p['patch_batch']} | checkpoint={p['patch_checkpoint']}")
    else:
        print('Patch       : none (whole image)')
    print(f"Checkpoint  : {Path(ck['network']).name}")
    print(f"Output      : {out}")
    print('Full config : run_config.json / checkpoint_info.json' if not dry_run else 'Validation passed; no reconstruction started.')
    print('=' * 66, flush=True)


def sample_start(row, index, total):
    print(f"\n[{index}/{total}] Reconstructing sample_{row['sample_id']:02d}", flush=True)


def sample_result(result, timing):
    print('\n' + '-' * 66)
    print(f"Sample {result['sample_id']:02d} | {result['model']} | R{result['mask']} | COMPLETE")
    print('-' * 66)
    print(f"{'Region':<13}{'Method':<10}{'PSNR(dB)':>12}{'SSIM':>12}{'NRMSE':>12}")
    for region, label in [('full384', 'Full-384'), ('center320', 'Center-320')]:
        for prefix, method in [('zf_', 'ZF'), ('', 'Recon')]:
            a,b,c = (result[f'{prefix}{k}_{region}'] for k in ('psnr','ssim','nrmse'))
            print(f"{label:<13}{method:<10}{a:>12.4f}{b:>12.5f}{c:>12.5f}")
    print('-' * 66)
    print(f"Recon time  : {timing['recon_time_s']:.2f} s")
    print(f"GPU peak    : {timing['peak_gpu_allocated_gib']:.2f} GiB allocated | {timing['peak_gpu_reserved_gib']:.2f} GiB reserved")
    print('-' * 66, flush=True)
