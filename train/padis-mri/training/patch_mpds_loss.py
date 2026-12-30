"""CoDiP MPDS. Specialize the independent OPA path to identical P64 pairs."""
import math

import torch

from torch_utils import persistence, training_stats
from training.patch_loss import Patch_EDMLoss
from training.patch_overlap_loss import _sample_overlap_geometry, _extract_patches, _position_maps


def mpds_energy(d1, d2, clean):
    """Per-pair mean over two channels, four directions and 62x62 centers."""
    e = (d1 + d2) * 0.5 - clean
    twice = 2 * e[..., 1:-1, 1:-1]
    h = torch.stack((
        e[..., 2:, 1:-1] - twice + e[..., :-2, 1:-1],
        e[..., 1:-1, 2:] - twice + e[..., 1:-1, :-2],
        e[..., 2:, 2:] - twice + e[..., :-2, :-2],
        e[..., 2:, :-2] - twice + e[..., :-2, 2:],
    ), dim=2) / math.sqrt(6)
    return h.square().mean((1, 2, 3, 4)).reshape(e.shape[0], 1, 1, 1)


@persistence.persistent_class
class MPDS_EDMLoss(Patch_EDMLoss):
    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=0.5,
                 lambda_overlap=1.25, active_patch_size=64, noise_mode='independent',
                 alignment_mode='symmetric', pair_geometry='identical',
                 spatial_weight_mode='uniform', consistency_weight='uniform',
                 global_conditioning=False, mpds_beta=0.5):
        super().__init__(P_mean=P_mean, P_std=P_std, sigma_data=sigma_data)
        if (lambda_overlap, active_patch_size, noise_mode, alignment_mode, pair_geometry,
                spatial_weight_mode, consistency_weight, global_conditioning) != (
                1.25, 64, 'independent', 'symmetric', 'identical', 'uniform', 'uniform', False):
            raise ValueError('MPDS requires identical symmetric CoDiP P64 pairs')
        if not math.isfinite(mpds_beta) or mpds_beta < 0:
            raise ValueError('mpds_beta must be finite and nonnegative')
        self.mpds_beta = mpds_beta
        self.active_patch_size = active_patch_size
        self.lambda_overlap = lambda_overlap

    def __call__(self, net, images, patch_size, resolution, labels=None, augment_pipe=None):
        if int(patch_size) != self.active_patch_size:
            return super().__call__(net, images, patch_size, resolution, labels, augment_pipe)
        if augment_pipe is not None:
            raise ValueError('MPDS requires --augment=0')

        # Preserve the baseline geometry sampler and RNG order, including unused offsets.
        batch = images.shape[0]
        top, left, *_ = _sample_overlap_geometry(images, 64)
        clean = _extract_patches(images, top, left, 64)
        pos = _position_maps(top, left, batch, 64, resolution, images.device)
        z = torch.randn([batch, 1, 1, 1], device=images.device)
        sigma = (z * self.P_std + self.P_mean).exp()
        weight = (sigma.square() + self.sigma_data ** 2) / (sigma * self.sigma_data).square()
        noisy1 = clean + sigma * torch.randn_like(clean)
        noisy2 = clean + sigma * torch.randn_like(clean)
        pred = net(torch.cat([noisy1, noisy2]), torch.cat([sigma, sigma]),
                   x_pos=torch.cat([pos, pos]),
                   class_labels=None if labels is None else torch.cat([labels, labels]),
                   augment_labels=None)
        d1, d2 = pred[:batch], pred[batch:]
        edm_loss = 0.5 * (weight * (d1 - clean).square() + weight * (d2 - clean).square())
        training_stats.report('Loss/edm', edm_loss.detach())
        aux_per_pair = (weight * (d2 - d1).square()).mean((1, 2, 3), keepdim=True)
        auxiliary_loss = aux_per_pair.expand_as(edm_loss)
        weighted_auxiliary = self.lambda_overlap * auxiliary_loss

        edm_mean = edm_loss.detach().mean().clamp_min(1e-12)
        raw_ratio = auxiliary_loss.detach().mean() / edm_mean
        weighted_ratio = weighted_auxiliary.detach().mean() / edm_mean

        training_stats.report('Loss/overlap_center_raw', aux_per_pair.detach())
        training_stats.report('Loss/overlap_center_raw_ratio', raw_ratio)
        training_stats.report(
            'Loss/overlap_center_weighted', weighted_auxiliary.detach()
        )
        training_stats.report('Loss/overlap_center_ratio', weighted_ratio)
        training_stats.report(
            'Loss/overlap_center_lambda',
            edm_loss.detach().new_tensor(self.lambda_overlap),
        )
        base = edm_loss + weighted_auxiliary
        if self.mpds_beta == 0:
            return base
        energy = mpds_energy(d1, d2, clean)
        added = self.mpds_beta * weight.reshape(batch, 1, 1, 1) * energy
        training_stats.report('Loss/mpds_weighted', added.detach())
        return base + added.expand_as(edm_loss)
