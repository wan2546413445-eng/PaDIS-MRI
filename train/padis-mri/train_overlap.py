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
from training import training_loop

import warnings

warnings.filterwarnings('ignore',
                        'Grad strides do not match bucket view strides')  # False warning printed by PyTorch 1.12.


# ----------------------------------------------------------------------------
# Parse a comma separated list of numbers or ranges and return a list of ints.
# Example: '1,2,5-10' returns [1, 2, 5, 6, 7, 8, 9, 10]

def parse_int_list(s):
    if isinstance(s, list): return s
    ranges = []
    range_re = re.compile(r'^(\d+)-(\d+)$')
    for p in s.split(','):
        m = range_re.match(p)
        if m:
            ranges.extend(range(int(m.group(1)), int(m.group(2)) + 1))
        else:
            ranges.append(int(p))
    return ranges


def parse_float_list(s):
    if isinstance(s, list): return s
    out = []
    for p in s.split(','):
        out.append(float(p))
    return out


# ----------------------------------------------------------------------------

@click.command()
@click.option('--nre-mode', type=click.Choice(['all', 'active']))
@click.option('--nre-checkpoint', type=click.Path(exists=True, dir_okay=False))
@click.option('--nre-sigma-max', type=float, default=0.3)
# Patch options
@click.option('--real_p', help='Full size image ratio', metavar='INT', type=click.FloatRange(min=0, max=1), default=0.5,
              show_default=True)
@click.option('--train_on_latents', help='Training on latent embeddings', metavar='BOOL', type=bool, default=False,
              show_default=True)
@click.option('--progressive', help='Training on latent embeddings', metavar='BOOL', type=bool, default=False,
              show_default=True)
@click.option('--padding', help='Zero padding for training', metavar='BOOL', type=bool, default=True, show_default=True)
@click.option('--four_channels', help='Number of Fourier embedding freqs', metavar='INT', type=int, default=1,
              show_default=True)
@click.option('--hash_channels', help='Number of hash embedding outputs', metavar='INT', type=int, default=1,
              show_default=True)
@click.option('--pad_width', help='Width on all sides of zero padding', metavar='INT', type=int, required=True)
@click.option('--patch-list', help='Comma-separated patch sizes, e.g. 96,192,384', type=str)
@click.option('--patch-probs', help='Comma-separated probabilities for patch sizes, e.g. 0.2,0.3,0.5', type=str)
# Main options.
@click.option('--outdir', help='Where to save the results', metavar='DIR', type=str, required=True)
@click.option('--data', help='Path to the dataset', metavar='ZIP|DIR', type=str, required=True)
@click.option('--cond', help='Train class-conditional model', metavar='BOOL', type=bool, default=False,
              show_default=True)
@click.option('--arch', help='Network architecture', metavar='ddpmpp|ncsnpp|adm',
              type=click.Choice(['ddpmpp', 'ncsnpp', 'adm']), default='ddpmpp', show_default=True)
@click.option('--backbone', help='Denoising backbone',
              metavar='songunet|glf_songunet|efficient_songunet|nc_restormer|nc_restormer_v2|nc_restormer_v2_sigma',
              type=click.Choice([
                  'songunet', 'glf_songunet', 'efficient_songunet', 'nc_restormer',
                  'nc_restormer_v2', 'nc_restormer_v2_sigma',
              ]),
              default='songunet', show_default=True)
@click.option('--use-global-fusion', help='Enable GLF global-local decoder fusion',
              metavar='BOOL', type=bool, default=False, show_default=True)
@click.option('--use-wavelet-fusion', help='Enable global-guided wavelet fusion',
              metavar='BOOL', type=bool, default=False, show_default=True)
@click.option('--precond', help='Preconditioning & loss function', metavar='vp|ve|edm',
              type=click.Choice(['vp', 've', 'edm', 'pedm']), default='pedm', show_default=True)
# Hyperparameters.
@click.option('--duration', help='Training duration', metavar='MIMG', type=click.FloatRange(min=0, min_open=True),
              default=200, show_default=True)
@click.option('--batch', help='Total batch size', metavar='INT', type=click.IntRange(min=1), default=512,
              show_default=True)
@click.option('--batch-gpu', help='Limit batch size per GPU', metavar='INT', type=click.IntRange(min=1))
@click.option('--cbase', help='Channel multiplier  [default: varies]', metavar='INT', type=int)
@click.option('--cres', help='Channels per resolution  [default: varies]', metavar='LIST', type=parse_int_list)
@click.option('--lr', help='Learning rate', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True), default=10e-4,
              show_default=True)
@click.option('--ema', help='EMA half-life', metavar='MIMG', type=click.FloatRange(min=0), default=0.5,
              show_default=True)
@click.option('--dropout', help='Dropout probability', metavar='FLOAT', type=click.FloatRange(min=0, max=1),
              default=0.13, show_default=True)
@click.option('--augment', help='Augment probability', metavar='FLOAT', type=click.FloatRange(min=0, max=1),
              default=0.12, show_default=True)
@click.option('--xflip', help='Enable dataset x-flips', metavar='BOOL', type=bool, default=False, show_default=True)
@click.option('--implicit_mlp', help='encoding coordbefore sending to the conv', metavar='BOOL', type=bool,
              default=False, show_default=True)
# Performance-related.
@click.option('--fp16', help='Enable mixed-precision training', metavar='BOOL', type=bool, default=False,
              show_default=True)
@click.option('--ls', help='Loss scaling', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True), default=1,
              show_default=True)
@click.option('--bench', help='Enable cuDNN benchmarking', metavar='BOOL', type=bool, default=True, show_default=True)
@click.option('--activation-checkpointing', help='Checkpoint NC-Restormer blocks during training', metavar='BOOL',
              type=bool, default=False, show_default=True)
@click.option('--cache', help='Cache dataset in CPU memory', metavar='BOOL', type=bool, default=True, show_default=True)
@click.option('--workers', help='DataLoader worker processes', metavar='INT', type=click.IntRange(min=1), default=1,
              show_default=True)
# I/O-related.
@click.option('--desc', help='String to include in result dir name', metavar='STR', type=str)
@click.option('--nosubdir', help='Do not create a subdirectory for results', is_flag=True)
@click.option('--tick', help='How often to print progress', metavar='KIMG', type=click.IntRange(min=1), default=50,
              show_default=True)
@click.option('--snap', help='How often to save snapshots', metavar='TICKS', type=click.IntRange(min=1), default=50,
              show_default=True)
@click.option('--dump', help='How often to dump state', metavar='TICKS', type=click.IntRange(min=1), default=500,
              show_default=True)
@click.option('--seed', help='Random seed  [default: random]', metavar='INT', type=int)
@click.option('--transfer', help='Transfer learning from network pickle', metavar='PKL|URL', type=str)
@click.option('--resume', help='Resume from previous training state', metavar='PT', type=str)
@click.option(
    '--overlap-mode',
    help='Overlap experiment mode',
    type=click.Choice(['same', 'diff', 'independent', 'same_center', 'single']),
    required=True,
)
@click.option(
    '--overlap-geometry',
    help='Paired crops: original shifted overlap or identical coordinates',
    type=click.Choice(['shifted', 'identical']),
    default='shifted',
    show_default=True,
)
@click.option(
    '--overlap-spatial-weight',
    help='Spatial weighting: original distance difference or uniform',
    type=click.Choice(['distance', 'uniform']),
    default='distance',
    show_default=True,
)
@click.option('--overlap-alignment', help='Alignment for independent/same_center modes',
              type=click.Choice(['directional', 'symmetric']),
              default='directional', show_default=True)
@click.option('--global-cross-attention', is_flag=True, help='Condition OPA patches on full-image K/V at the SongUNet bottleneck')
@click.option('--joint-ct-context', type=bool, default=False, show_default=True,
              help='Joint noisy local patch + downsampled noisy full-field condition')
@click.option('--overlap-consistency-weight', type=click.Choice(['uniform', 'gt_aware']), default='uniform', show_default=True)
@click.option('--lambda-overlap', help='Overlap auxiliary loss weight', type=float, default=0.01, show_default=True)
@click.option('--min-noise-ratio', help='Minimum valid diff-mode noise ratio', type=float, default=1.25,
              show_default=True)
@click.option('--max-noise-ratio', help='Maximum valid diff-mode noise ratio', type=float, default=3.0,
              show_default=True)
@click.option('-n', '--dry-run', help='Print training options and exit', is_flag=True)
@click.option('--wdr', is_flag=True)
@click.option('--stage-depths', type=parse_int_list, default=None)
@click.option('--lsc-branches', type=click.Choice(['0', '3']), default='0', show_default=True)
@click.option('--ca-ndgr', is_flag=True, default=False, help='Project static CoDiP Adam displacements')
@click.option('--ms-ncdc', is_flag=True, default=False, help='Dynamic dual-scale SDC in four level-0 encoder blocks')
@click.option('--balanced-lsc', is_flag=True, help='Balance SDC coefficients in LSC3')
@click.option('--lsc-scale-shift', is_flag=True, help='Use scale-shift in ordinary BSS-LSC blocks')
def main(**kwargs):
    """Train diffusion-based generative model using the techniques described in the
    paper "Elucidating the Design Space of Diffusion-Based Generative Models".

    Examples:

    # Train DDPM++ model for class-conditional CIFAR-10 using 8 GPUs
    torchrun --standalone --nproc_per_node=8 train.py --outdir=training-runs \\
        --data=datasets/cifar10-32x32.zip --cond=1 --arch=ddpmpp
    """
    opts = dnnlib.EasyDict(kwargs)
    if opts.overlap_mode == 'single' and (
            opts.precond != 'pedm' or opts.lambda_overlap != 0
            or opts.overlap_consistency_weight != 'uniform'
            or opts.global_cross_attention or opts.joint_ct_context or opts.get('pfw_cache')):
        raise click.UsageError('Single Patch EDM requires --precond=pedm --lambda-overlap=0 without paired/global losses')
    if opts.ms_ncdc and not opts.balanced_lsc:
        raise click.UsageError('--ms-ncdc requires --balanced-lsc')
    # BSS-LSC is opt-in; the original OPA configuration is unchanged.
    if opts.balanced_lsc or opts.lsc_scale_shift or opts.lsc_branches != '0':
        if not (opts.balanced_lsc and opts.lsc_scale_shift and opts.lsc_branches == '3'):
            raise click.UsageError('BSS-LSC requires --balanced-lsc --lsc-scale-shift --lsc-branches=3')
        if (opts.backbone != 'songunet' or opts.arch != 'ddpmpp' or opts.precond != 'pedm'
                or opts.global_cross_attention or opts.joint_ct_context or opts.wdr
                or opts.stage_depths is not None or opts.implicit_mlp or opts.get('pfw_cache')):
            raise click.UsageError('BSS-LSC requires the standalone ddpmpp/songunet/pedm backbone')
    if opts.overlap_consistency_weight == 'gt_aware' and (
        (opts.precond, opts.overlap_mode, opts.overlap_geometry, opts.overlap_alignment, opts.overlap_spatial_weight)
        != ('pedm', 'independent', 'identical', 'symmetric', 'uniform')
        or opts.get('pfw_cache') or opts.joint_ct_context or opts.global_cross_attention or opts.backbone != 'songunet'
    ):
        raise click.ClickException('GT-aware OPA requires plain independent/identical/symmetric/uniform patch EDM')
    if opts.global_cross_attention:
        if opts.joint_ct_context or opts.backbone != 'songunet' or opts.arch != 'ddpmpp' or opts.precond != 'pedm':
            raise click.ClickException('--global-cross-attention requires ddpmpp/songunet/pedm with --joint-ct-context=False')
        if opts.overlap_mode not in ('independent', 'same_center') or opts.augment:
            raise click.ClickException('--global-cross-attention requires an independent or same_center loss and --augment=0')
        if opts.cbase not in (None, 128) or opts.cres not in (None, [2, 2, 2]):
            raise click.ClickException('--global-cross-attention requires --cbase=128 and --cres=2,2,2')
    if opts.joint_ct_context and (
        opts.backbone != 'songunet' or opts.precond != 'pedm'
        or opts.overlap_mode != 'independent'
    ):
        raise click.ClickException(
            '--joint-ct-context requires --backbone=songunet '
            '--precond=pedm --overlap-mode=independent')
    if (
        opts.overlap_geometry != 'shifted'
        or opts.overlap_spatial_weight != 'distance'
    ) and (
        opts.precond != 'pedm'
        or opts.overlap_mode not in ('independent', 'same_center')
    ):
        raise click.ClickException(
            'Non-default --overlap-geometry/--overlap-spatial-weight '
            'requires --precond=pedm and '
            '--overlap-mode=independent or same_center'
        )

    if opts.overlap_geometry == 'identical':
        if opts.overlap_spatial_weight != 'uniform':
            raise click.ClickException(
                '--overlap-geometry=identical requires '
                '--overlap-spatial-weight=uniform'
            )

        if (
            opts.lambda_overlap > 0
            and opts.overlap_alignment != 'symmetric'
        ):
            raise click.ClickException(
                '--overlap-geometry=identical with --lambda-overlap>0 '
                'requires --overlap-alignment=symmetric'
            )
    if opts.overlap_alignment != 'directional' and (
        opts.precond != 'pedm' or opts.overlap_mode not in ('independent', 'same_center')
    ):
        raise click.ClickException(
            '--overlap-alignment=symmetric requires --precond=pedm and '
            '--overlap-mode=independent or same_center'
        )
    if opts.use_wavelet_fusion and not opts.use_global_fusion:
        raise click.ClickException('--use-wavelet-fusion requires --use-global-fusion=True')
    if opts.backbone == 'glf_songunet' and not opts.use_global_fusion:
        raise click.ClickException('--backbone=glf_songunet requires --use-global-fusion=True')
    if opts.backbone != 'glf_songunet' and (
        opts.use_global_fusion or opts.use_wavelet_fusion
    ):
        raise click.ClickException('GLF fusion switches require --backbone=glf_songunet')
    torch.multiprocessing.set_start_method('spawn')
    dist.init()

    # Initialize config dict.
    c = dnnlib.EasyDict()
    c.dataset_kwargs = dnnlib.EasyDict(class_name='training.dataset.ImageFolderDatasetX', path=opts.data,
                                       use_labels=opts.cond, xflip=opts.xflip, cache=opts.cache)
    c.data_loader_kwargs = dnnlib.EasyDict(pin_memory=True, num_workers=opts.workers, prefetch_factor=2)
    c.network_kwargs = dnnlib.EasyDict()
    c.loss_kwargs = dnnlib.EasyDict()
    c.optimizer_kwargs = dnnlib.EasyDict(class_name='torch.optim.Adam', lr=opts.lr, betas=[0.9, 0.999], eps=1e-8)
    c.real_p = opts.real_p
    c.train_on_latents = opts.train_on_latents
    c.progressive = opts.progressive
    c.padding = opts.padding
    c.four_channels = opts.four_channels
    c.hash_channels = opts.hash_channels
    c.pad_width = opts.pad_width

    if opts.patch_list is not None:
        c.patch_list = parse_int_list(opts.patch_list)
    if opts.patch_probs is not None:
        c.patch_probs = parse_float_list(opts.patch_probs)

    # Validate dataset options.
    # try:
    #     dataset_obj = dnnlib.util.construct_class_by_name(**c.dataset_kwargs)
    #     dataset_name = dataset_obj.name
    #     c.dataset_kwargs.resolution = dataset_obj.resolution # be explicit about dataset resolution
    #     c.dataset_kwargs.max_size = len(dataset_obj) # be explicit about dataset size
    #     #print(len(dataset_obj))
    #     if opts.cond and not dataset_obj.has_labels:
    #         raise click.ClickException('--cond=True requires labels specified in dataset.json')
    #     del dataset_obj # conserve memory
    # except IOError as err:
    #     raise click.ClickException(f'--data: {err}')

    # Network architecture.
    nc_backbones = ('nc_restormer', 'nc_restormer_v2', 'nc_restormer_v2_sigma')
    if opts.backbone in ('glf_songunet', 'efficient_songunet', *nc_backbones) and opts.arch != 'ddpmpp':
        raise click.ClickException(f'--backbone={opts.backbone} requires --arch=ddpmpp')
    if opts.backbone in ('glf_songunet', 'efficient_songunet', *nc_backbones) and opts.precond != 'pedm':
        raise click.ClickException(f'--backbone={opts.backbone} requires --precond=pedm')
    if opts.backbone in nc_backbones and (opts.cbase is not None or opts.cres is not None):
        raise click.ClickException('NC-Restormer uses its fixed dim=80 three-scale configuration; omit --cbase/--cres')
    if opts.arch == 'ddpmpp':
        if opts.backbone in nc_backbones:
            model_types = {
                'nc_restormer': 'NoiseConditionedRestormer',
                'nc_restormer_v2': 'NoiseConditionedRestormerV2',
                'nc_restormer_v2_sigma': 'NoiseConditionedRestormerV2Sigma',
            }
            c.network_kwargs.update(
                model_type=model_types[opts.backbone],
                dim=80,
                num_blocks=[2, 3, 4],
                num_decoder_blocks=[3, 2],
                num_refinement_blocks=2,
                heads=[2, 4, 8],
                ffn_expansion_factor=2.0,
                bias=False,
                layer_norm_type='WithBias',
                condition_dim=320,
                noise_embedding_size=256,
                activation_checkpointing=opts.activation_checkpointing,
            )
            if opts.backbone in ('nc_restormer_v2', 'nc_restormer_v2_sigma'):
                c.network_kwargs.update(
                    decoder_level1_dim=96,
                    decoder_level1_heads=2,
                    gate_bias=0.1,
                    output_init_std=1e-3,
                )
            if opts.backbone == 'nc_restormer_v2_sigma':
                c.network_kwargs.update(
                    modulation_init_std=0.01,
                    fourier_bandwidth=1.0,
                    fourier_seed=2024,
                )
        else:
            if opts.backbone == 'efficient_songunet':
                model_type = 'EfficientSongUNet'
            elif opts.backbone == 'glf_songunet':
                model_type = 'GLFSongUNet'
            else:
                model_type = 'SongUNet'
            c.network_kwargs.update(model_type=model_type, embedding_type='positional', encoder_type='standard',
                                    decoder_type='standard')
            c.network_kwargs.update(channel_mult_noise=1, resample_filter=[1, 1], model_channels=128,
                                    channel_mult=[2, 2, 2], hash_channels=c.hash_channels)
            if opts.backbone == 'glf_songunet':
                c.network_kwargs.update(
                    use_global_fusion=opts.use_global_fusion,
                    use_wavelet_fusion=opts.use_wavelet_fusion,
                )
    elif opts.arch == 'ncsnpp':
        c.network_kwargs.update(model_type='SongUNet', embedding_type='fourier', encoder_type='residual',
                                decoder_type='standard')
        c.network_kwargs.update(channel_mult_noise=2, resample_filter=[1, 3, 3, 1], model_channels=128,
                                channel_mult=[2, 2, 2])
    else:
        assert opts.arch == 'adm'
        c.network_kwargs.update(model_type='DhariwalUNet', model_channels=192, channel_mult=[1, 2, 3, 4])

    # Preconditioning & loss function.
    if opts.precond == 'vp':
        c.network_kwargs.class_name = 'training.networks.VPPrecond'
        c.loss_kwargs.class_name = 'training.loss.VPLoss'
    elif opts.precond == 've':
        c.network_kwargs.class_name = 'training.networks.VEPrecond'
        c.loss_kwargs.class_name = 'training.loss.VELoss'
    elif opts.precond == 'pedm':
        c.network_kwargs.class_name = ('training.joint_context.JointContextEDMPrecond'
                                      if opts.joint_ct_context else 'training.networks.Patch_EDMPrecond')
        if opts.global_cross_attention:
            c.network_kwargs.class_name = 'training.joint_context.GlobalContextEDMPrecond'
        c.network_kwargs.sigma_data = 0.5

        if opts.overlap_mode == 'single':
            c.loss_kwargs.update(class_name='training.patch_loss.Patch_EDMLoss',
                                 P_mean=-1.2, P_std=1.2, sigma_data=0.5)
        elif opts.overlap_mode == 'same':
            c.loss_kwargs.class_name = 'training.patch_overlap_loss.SameNoiseOverlapPatch_EDMLoss'
            c.loss_kwargs.update(
                P_mean=-1.2, P_std=1.2, sigma_data=0.5,
                lambda_overlap=opts.lambda_overlap, overlap_mode='same',
            )

        elif opts.overlap_mode == 'diff':
            c.loss_kwargs.class_name = 'training.patch_overlap_loss.DifferentNoiseOverlapPatch_EDMLoss'
            c.loss_kwargs.update(
                P_mean=-1.2, P_std=1.2, sigma_data=0.5,
                lambda_overlap=opts.lambda_overlap,
                min_noise_ratio=opts.min_noise_ratio,
                max_noise_ratio=opts.max_noise_ratio,
                overlap_mode='diff',
            )

        elif opts.overlap_mode in ('independent', 'same_center'):
            # 当前几何引导 OC：只改变重叠区域的噪声相关性，保留双 GT 和 OC 公式。
            # independent: 两个 patch 各自加入独立高斯噪声。
            # same_center: 先对整图加一份噪声，再裁剪两个重叠 patch。
            # 16、32 使用单视图 EDM，64 使用配对 OPA。
            noise_mode = 'same' if opts.overlap_mode == 'same_center' else 'independent'
            c.loss_kwargs.class_name = (
                'training.patch_overlap_independent_loss.'
                'IndependentNoiseOverlapPatch_EDMLoss'
            )
            c.loss_kwargs.update(
                P_mean=-1.2, P_std=1.2, sigma_data=0.5,
                lambda_overlap=opts.lambda_overlap,
                active_patch_size=64,
                noise_mode=noise_mode,
                alignment_mode=opts.overlap_alignment,
                pair_geometry=opts.overlap_geometry,
                spatial_weight_mode=opts.overlap_spatial_weight,
                consistency_weight=opts.overlap_consistency_weight,
                global_conditioning=(opts.backbone == 'glf_songunet'),
            )

        else:
            raise click.ClickException(f'Unsupported overlap mode: {opts.overlap_mode}')

    else:
        assert opts.precond == 'edm'
        c.network_kwargs.class_name = 'training.networks.EDMPrecond'
        c.loss_kwargs.class_name = 'training.loss.EDMLoss'

    if opts.get('pfw_cache') is not None:
        c.foreground_cache = opts.pfw_cache
        c.loss_kwargs = dnnlib.EasyDict(class_name='training.opa_pfw_loss.OPAPFWLoss',
                                        lambda_overlap=opts.lambda_overlap, w_max=opts.pfw_w_max,
                                        P_mean=-1.2, P_std=1.2, sigma_data=0.5)
    if opts.joint_ct_context:
        c.loss_kwargs.joint_context = True

    # Network options.
    if opts.cbase is not None:
        c.network_kwargs.model_channels = opts.cbase
    if opts.cres is not None:
        c.network_kwargs.channel_mult = opts.cres
    if opts.augment:
        c.augment_kwargs = dnnlib.EasyDict(class_name='training.augment.AugmentPipe', p=opts.augment)
        c.augment_kwargs.update(xflip=1e8, yflip=1, scale=1, rotate_frac=1, aniso=1, translate_frac=1)
        c.network_kwargs.augment_dim = 9
        # c.augment_kwargs.update(brightness=1, contrast=1, lumaflip=1, hue=1, saturation=1)
        # c.network_kwargs.augment_dim = 6
    if opts.implicit_mlp:
        c.network_kwargs.implicit_mlp = True
    if opts.wdr or opts.stage_depths:
        if c.network_kwargs.model_type != 'SongUNet':
            raise click.UsageError('WDR and stage depths require SongUNet')
        c.network_kwargs.num_blocks = opts.stage_depths or [3, 4, 4]
        c.network_kwargs.wdr = opts.wdr
    if opts.balanced_lsc:
        c.network_kwargs.update(lsc_branches=3, balanced_lsc=True, lsc_scale_shift=True)
        if opts.ms_ncdc:
            c.network_kwargs.ms_ncdc = True
    c.network_kwargs.update(dropout=opts.dropout, use_fp16=opts.fp16)

    if opts.nre_mode:
        single_nre = opts.overlap_mode == 'single'
        expected_loss = ('training.patch_loss.Patch_EDMLoss' if single_nre else
                         'training.patch_overlap_independent_loss.IndependentNoiseOverlapPatch_EDMLoss')
        paired_ok = (opts.overlap_mode == 'independent' and opts.overlap_alignment == 'symmetric'
                     and opts.overlap_geometry == 'identical' and opts.overlap_spatial_weight == 'uniform'
                     and opts.overlap_consistency_weight == 'uniform' and opts.lambda_overlap == 1.25)
        if (not opts.nre_checkpoint or opts.resume or opts.transfer or opts.balanced_lsc
                or opts.wdr or opts.stage_depths or opts.backbone != 'songunet'
                or opts.augment or opts.implicit_mlp or opts.train_on_latents or opts.cond
                or opts.four_channels != 1 or opts.hash_channels != 1
                or c.network_kwargs.class_name != 'training.networks.Patch_EDMPrecond'
                or c.loss_kwargs.class_name != expected_loss
                or not (single_nre or paired_ok)
                or opts.cbase != 128 or opts.arch != 'ddpmpp'
                or c.network_kwargs.channel_mult != [2, 2, 2]
                or not 0 < opts.nre_sigma_max < float('inf')):
            raise click.UsageError('Use bash/run_opa_nre.sh with a Tail20 checkpoint (single E0 or paired OPA)')
        if single_nre:
            c.loss_kwargs.class_name = 'training.patch_loss_nre.SinglePatchNRE_EDMLoss'
        c.network_kwargs.update(class_name='training.networks_opa_nre.OPANRE',
                                nre_mode=opts.nre_mode, nre_sigma_max=opts.nre_sigma_max,
                                nre_checkpoint=opts.nre_checkpoint)
    elif opts.nre_checkpoint:
        raise click.UsageError('--nre-checkpoint requires --nre-mode')

    # Training options.
    c.total_kimg = max(int(opts.duration * 1000), 1)
    c.ema_halflife_kimg = int(opts.ema * 1000)
    c.update(batch_size=opts.batch, batch_gpu=opts.batch_gpu)
    c.update(loss_scaling=opts.ls, cudnn_benchmark=opts.bench)
    c.update(kimg_per_tick=opts.tick, snapshot_ticks=opts.snap, state_dump_ticks=opts.dump)

    if opts.ca_ndgr:
        if (not opts.balanced_lsc or opts.ms_ncdc or opts.fp16 or dist.get_world_size() != 1
                or opts.cbase != 128 or opts.cres != [2, 2, 2] or opts.augment
                or opts.progressive or opts.cond or opts.train_on_latents or opts.ls != 1
                or opts.batch != 4 or opts.batch_gpu != 1 or opts.dropout != .05
                or c.get('patch_list') != [16, 32, 64] or c.get('patch_probs') != [.2, .3, .5]
                or not c.loss_kwargs.class_name.endswith('.IndependentNoiseOverlapPatch_EDMLoss')
                or opts.overlap_mode != 'independent' or opts.lambda_overlap != 1.25
                or opts.overlap_alignment != 'symmetric' or opts.overlap_geometry != 'identical'
                or opts.overlap_consistency_weight != 'uniform' or opts.overlap_spatial_weight != 'uniform'):
            raise click.UsageError('CA-NDGR requires the exact one-GPU FP32 C128 static OPA1.25 template in bash/run_codip_ca_ndgr.sh')
        c.ca_ndgr = True

    # Random seed.
    if opts.seed is not None:
        c.seed = opts.seed
    else:
        seed = torch.randint(1 << 31, size=[], device=torch.device('cuda'))
        torch.distributed.broadcast(seed, src=0)
        c.seed = int(seed)

    # Transfer learning and resume.
    if opts.transfer is not None:
        if opts.resume is not None:
            raise click.ClickException('--transfer and --resume cannot be specified at the same time')
        c.resume_pkl = opts.transfer
        c.ema_rampup_ratio = None
    elif opts.resume is not None:
        match = re.fullmatch(r'training-state-(\d+).pt', os.path.basename(opts.resume))
        if not match or not os.path.isfile(opts.resume):
            raise click.ClickException('--resume must point to training-state-*.pt from a previous training run')
        c.resume_pkl = os.path.join(os.path.dirname(opts.resume), f'network-snapshot-{match.group(1)}.pkl')
        c.resume_kimg = int(match.group(1))
        c.resume_state_dump = opts.resume

    # Description string.
    cond_str = 'cond' if c.dataset_kwargs.use_labels else 'uncond'
    dtype_str = 'fp16' if c.network_kwargs.use_fp16 else 'fp32'
    dataset_name = 'aapm_3'
    desc = f'{dataset_name:s}-{cond_str:s}-{opts.arch:s}-{opts.precond:s}-gpus{dist.get_world_size():d}-batch{c.batch_size:d}-{dtype_str:s}'
    if opts.backbone == 'nc_restormer':
        desc += '-nc-restormer'
    elif opts.backbone == 'nc_restormer_v2':
        desc += '-nc-restormer-v2'
    elif opts.backbone == 'nc_restormer_v2_sigma':
        desc += '-nc-restormer-v2-sigma'
    elif opts.backbone == 'glf_songunet':
        desc += '-glf-global'
        if opts.use_wavelet_fusion:
            desc += '-wavelet'
    lambda_tag = str(opts.lambda_overlap).replace('.', 'p')

    if opts.global_cross_attention:
        desc += '-global-cross-attn'
    if opts.overlap_mode == 'single':
        desc += '-e0-single'
    elif opts.overlap_mode == 'same':
        desc += f'-overlap-same-lam{lambda_tag}'

    elif opts.overlap_mode == 'diff':
        min_ratio_tag = str(opts.min_noise_ratio).replace('.', 'p')
        max_ratio_tag = str(opts.max_noise_ratio).replace('.', 'p')
        desc += f'-overlap-diff-lam{lambda_tag}-r{min_ratio_tag}-{max_ratio_tag}'

    elif opts.overlap_mode == 'independent':
        desc += f'-overlap-independent-center-lam{lambda_tag}-p64'
    elif opts.overlap_mode == 'same_center':
        desc += f'-overlap-same-center-lam{lambda_tag}-p64'
    if opts.overlap_mode in ('independent', 'same_center'):
        desc += f'-align-{opts.overlap_alignment}'

        if (
                opts.overlap_geometry != 'shifted'
                or opts.overlap_spatial_weight != 'distance'
        ):
            desc += (
                f'-geom-{opts.overlap_geometry}'
                f'-spatial-{opts.overlap_spatial_weight}'
            )
    if opts.nre_mode:
        desc += '-nre-' + opts.nre_mode
        if opts.nre_mode == 'active':
            desc += '-smax' + str(opts.nre_sigma_max).replace('.', 'p')
    if opts.balanced_lsc:
        desc += ('-ca-ndgr' if opts.ca_ndgr else '') + '-bss-lsc' + ('-ms-ncdc' if opts.ms_ncdc else '')
    if opts.desc is not None:
        desc += f'-{opts.desc}'

    # Pick output directory.
    if dist.get_rank() != 0:
        c.run_dir = None
    elif opts.nosubdir:
        c.run_dir = opts.outdir
    else:
        prev_run_dirs = []
        if os.path.isdir(opts.outdir):
            prev_run_dirs = [x for x in os.listdir(opts.outdir) if os.path.isdir(os.path.join(opts.outdir, x))]
        prev_run_ids = [re.match(r'^\d+', x) for x in prev_run_dirs]
        prev_run_ids = [int(x.group()) for x in prev_run_ids if x is not None]
        cur_run_id = max(prev_run_ids, default=-1) + 1
        c.run_dir = os.path.join(opts.outdir, f'{cur_run_id:05d}-{desc}')
        assert not os.path.exists(c.run_dir)

    # Print options.
    dist.print0()
    dist.print0('Training options:')
    dist.print0(json.dumps(c, indent=2))
    dist.print0()
    dist.print0(f'Output directory:        {c.run_dir}')
    dist.print0(f'Dataset path:            {c.dataset_kwargs.path}')
    dist.print0(f'Class-conditional:       {c.dataset_kwargs.use_labels}')
    dist.print0(f'Network architecture:    {opts.arch}')
    dist.print0(f'Denoising backbone:      {opts.backbone}')
    if opts.balanced_lsc:
        dist.print0('BSS-LSC:                  3 branches, balanced SDC, scale-shift')
    if opts.backbone == 'glf_songunet':
        dist.print0(f'Global fusion:           {opts.use_global_fusion}')
        dist.print0(f'Wavelet fusion:          {opts.use_wavelet_fusion}')
    dist.print0(f'Preconditioning & loss:  {opts.precond}')
    method = 'E0' if opts.overlap_mode == 'single' else 'OPA'
    if opts.nre_mode:
        method += '-NRE-' + opts.nre_mode.title()
    if opts.overlap_mode == 'single' or opts.nre_mode:
        dist.print0(f'Method:                  {method}')
        dist.print0(f'P64 views per source:    {1 if opts.overlap_mode == "single" else 2}')
    dist.print0(f'Overlap mode:            {opts.overlap_mode}')
    dist.print0(f'Overlap loss weight:     {opts.lambda_overlap}')
    if opts.overlap_mode in ('independent', 'same_center'):
        dist.print0('Active overlap patch:    64')
        dist.print0(f"OC noise correlation:    {c.loss_kwargs.get('noise_mode', opts.overlap_mode)}")
        dist.print0(f"OC pair geometry:        {c.loss_kwargs.get('pair_geometry', opts.overlap_geometry)}")
        dist.print0(f"OC spatial weight:       {c.loss_kwargs.get('spatial_weight_mode', opts.overlap_spatial_weight)}")
    dist.print0(f'Number of GPUs:          {dist.get_world_size()}')
    dist.print0(f'Batch size:              {c.batch_size}')
    dist.print0(f'Mixed-precision:         {c.network_kwargs.use_fp16}')
    dist.print0()

    # Dry run?
    if opts.dry_run:
        dist.print0('Dry run; exiting.')
        return

    # Create output directory.
    dist.print0('Creating output directory...')
    if dist.get_rank() == 0:
        os.makedirs(c.run_dir, exist_ok=True)
        with open(os.path.join(c.run_dir, 'training_options.json'), 'wt') as f:
            json.dump(c, f, indent=2)
        dnnlib.util.Logger(file_name=os.path.join(c.run_dir, 'log.txt'), file_mode='a', should_flush=True)

    # Train.
    training_loop.training_loop(**c)


# ----------------------------------------------------------------------------

if __name__ == "__main__":
    main()

# ----------------------------------------------------------------------------
