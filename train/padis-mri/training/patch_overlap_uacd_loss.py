"""Independent GT-OPA-UACD experiment copied from the existing OPA implementation.
Only the detached GT-error exponential gate changes the active objective.
MRI adaptation of the uncertainty-normalized exponential weighting, not full distillation.


实验 1：lambda_overlap=0
    Paired-sampling control。仍使用全部源图像和双 patch 前向，
    但不加入重叠一致性梯度。

实验 2：lambda_overlap>0
    两个重叠 patch 使用相同 sigma、独立高斯噪声；
    更靠近 patch 边界的预测向更靠近 patch 内部的预测学习。

alignment_mode='directional' 保留内部引导边界；'symmetric' 对两侧施加辅助梯度。
仅在 active_patch_size（默认 64）上启用上述配对训练。
16×16 和 32×32 分支保持作者原始 Patch_EDMLoss 不变。
"""

import os
import sys

import torch

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from torch_utils import persistence, training_stats
from training.patch_loss import Patch_EDMLoss
from training.patch_overlap_loss import (
    _boundary_distances,
    _extract_patches,
    _overlap_views,
    _position_maps,
    _sample_overlap_geometry,
)


@torch.no_grad()
def gt_exp_weight(d1, d2, clean):
    a, b = d1.float(), d2.float()
    target = clean.float()
    # One uncertainty per complex pixel, shared by real/imaginary channels.
    # Normalize independently within each patch, then attenuate uncertainty.
    uncertainty = 0.5 * ((a - target).square() + (b - target).square()).mean(1, keepdim=True)
    mean_u = uncertainty.mean(dim=(2, 3), keepdim=True)
    return torch.exp(-uncertainty / (mean_u + 1e-12))


@torch.no_grad()
def report_gt_exp_weights(w, sigma, lam):
    # Pixel moments per pair, then fixed-size reductions without host synchronization.
    pixels = w.shape[-2] * w.shape[-1]
    totals = w.sum((1, 2, 3))
    squares = w.square().sum((1, 2, 3))
    sigma = sigma.flatten()
    for name, mask in (('all', torch.ones_like(sigma)), ('sigma_lt_0p1', sigma < 0.1),
                       ('sigma_0p1_to_1', (sigma >= 0.1) & (sigma < 1)), ('sigma_ge_1', sigma >= 1)):
        count = mask.sum() * pixels
        total = (totals * mask).sum()
        square = (squares * mask).sum()
        training_stats.report_moments('GT_OPA_UACD/' + name + '/weight', torch.stack((count, total, square)))
        training_stats.report_moments('GT_OPA_UACD/' + name + '/lambda_eff',
                                      torch.stack((count, lam * total, lam ** 2 * square)))


@persistence.persistent_class
class UncertaintyAwareOverlapPatch_EDMLoss(Patch_EDMLoss):
    """仅在指定 patch 尺度上启用独立噪声、中心引导的一致性约束。"""

    def __init__(
            self, P_mean=-1.2, P_std=1.2, sigma_data=0.5,
            lambda_overlap=1.0, active_patch_size=64,
            noise_mode='independent', alignment_mode='directional',
            pair_geometry='shifted', spatial_weight_mode='distance',
            joint_context=False,
            global_conditioning=False, legacy_global_context=False, legacy_context_kwargs=None,
            consistency_weight="gt_exp",
    ):
        super().__init__(
            P_mean=P_mean,
            P_std=P_std,
            sigma_data=sigma_data,
        )

        if lambda_overlap < 0:
            raise ValueError('lambda_overlap must be >= 0')

        if noise_mode not in ('same', 'independent'):
            raise ValueError(f'Invalid noise_mode: {noise_mode}')

        if alignment_mode not in ('directional', 'symmetric'):
            raise ValueError(f'Invalid alignment_mode: {alignment_mode}')

        if pair_geometry not in ('shifted', 'identical'):
            raise ValueError(f'Invalid pair_geometry: {pair_geometry}')

        if spatial_weight_mode not in ('distance', 'uniform'):
            raise ValueError(
                f'Invalid spatial_weight_mode: {spatial_weight_mode}'
            )

        if pair_geometry == 'identical':
            if spatial_weight_mode != 'uniform':
                raise ValueError(
                    'identical geometry requires spatial_weight_mode=uniform'
                )
            if lambda_overlap > 0 and alignment_mode != 'symmetric':
                raise ValueError(
                    'identical geometry with lambda_overlap>0 '
                    'requires alignment_mode=symmetric'
                )

        if consistency_weight not in ("uniform", "gt_exp"):
            raise ValueError("Unknown consistency weight")
        if consistency_weight == "gt_exp" and (
            (noise_mode, pair_geometry, alignment_mode, spatial_weight_mode, active_patch_size)
            != ("independent", "identical", "symmetric", "uniform", 64)
            or joint_context or global_conditioning or legacy_global_context
        ):
            raise ValueError("GT-OPA-UACD requires independent/identical/symmetric/uniform patch64")
        self.consistency_weight = consistency_weight
        self.alignment_mode = alignment_mode
        self.lambda_overlap = float(lambda_overlap)
        self.active_patch_size = int(active_patch_size)
        self.noise_mode = noise_mode
        self.pair_geometry = pair_geometry
        self.spatial_weight_mode = spatial_weight_mode
        self.joint_context = bool(joint_context)
        if self.joint_context and self.noise_mode != 'independent':
            raise ValueError('Joint CT conditioning requires independent view noise')
        self.legacy_context_loss = None
        if legacy_global_context:
            from training.patch_loss_globalcond import GlobalContextPatch_EDMLoss
            if joint_context or global_conditioning:
                raise ValueError("Select one global conditioning mode")
            self.legacy_context_loss = GlobalContextPatch_EDMLoss(
                P_mean=P_mean, P_std=P_std, sigma_data=sigma_data, **(legacy_context_kwargs or {}))
        self.global_conditioning = bool(global_conditioning)

        print(
            f'[OC] noise_mode={self.noise_mode}, '
            f'alignment_mode={self.alignment_mode}, '
            f'lambda={self.lambda_overlap}, '
            f'pair_geometry={self.pair_geometry}, '
            f'spatial_weight_mode={self.spatial_weight_mode}, '
            f'global_conditioning={self.global_conditioning}'
        )
    def __call__(
        self, net, images, patch_size, resolution,
        labels=None, augment_pipe=None,
    ):
        # 16×16 和 32×32 分支完全沿用作者原始 Patch_EDMLoss。
        legacy = getattr(self, 'legacy_context_loss', None)
        if int(patch_size) != self.active_patch_size:
            if legacy is not None:
                return legacy(net, images, patch_size, resolution, labels, augment_pipe)
            return super().__call__(
                net=net, images=images, patch_size=patch_size,
                resolution=resolution, labels=labels,
                augment_pipe=augment_pipe,
            )

        # 当前正式训练使用 --augment=0。若启用随机几何增强，
        # 两个 patch 的物理重叠对应关系可能被破坏，因此直接报错。
        if augment_pipe is not None:
            raise ValueError('Independent overlap 实验要求训练参数 --augment=0')

        # 使用本轮加载的全部源图像，不再随机丢弃一半样本。
        # 显存通过 --batch-gpu=1 和梯度累积控制。
        pair_batch = images.shape[0]
        clean_full = images
        labels_pair_source = labels

        if pair_batch < 1:
            raise ValueError('当前 batch 中没有可用图像')

        # 每张完整图像裁取一对水平或竖直半 patch 平移的重叠 patch。
        top1, left1, top2, left2, horizontal, overlap = _sample_overlap_geometry(
            clean_full, int(patch_size))

        # 默认沿用原来的错位裁剪。
        pair_geometry = getattr(self, 'pair_geometry', 'shifted')

        if pair_geometry == 'identical':
            # 第二个 Patch 使用第一个 Patch 的裁剪坐标。
            top2, left2 = top1, left1

        clean1 = _extract_patches(clean_full, top1, left1, int(patch_size))
        clean2 = _extract_patches(clean_full, top2, left2, int(patch_size))

        if legacy is not None:
            resolution = clean_full.shape[2]  # Historical coordinates use padded image height.
        pos1 = _position_maps(top1, left1, pair_batch, int(patch_size), resolution, images.device)
        pos2 = _position_maps(top2, left2, pair_batch, int(patch_size), resolution, images.device)

        # 两个Patch共享相同的噪声水平 sigma
        rnd_normal = torch.randn(
            [pair_batch, 1, 1, 1],
            device=images.device,
        )

        sigma = (
                rnd_normal * self.P_std + self.P_mean
        ).exp()

        weight = (
                         sigma.square() + self.sigma_data ** 2
                 ) / (sigma * self.sigma_data).square()

        if self.joint_context:
            # Two independent full-field noises, shared clean source and sigma.
            # Crop identical local coordinates from the corresponding field.
            noisy_full1 = clean_full + sigma * torch.randn_like(clean_full)
            noisy_full2 = clean_full + sigma * torch.randn_like(clean_full)
            noisy1 = _extract_patches(noisy_full1, top1, left1, int(patch_size))
            noisy2 = _extract_patches(noisy_full2, top2, left2, int(patch_size))
        else:
            if self.noise_mode == 'same':
                # Same Noise:
                # 先在完整MRI图像上生成一次噪声
                # 再裁剪两个重叠Patch
                noisy_full = clean_full + sigma * torch.randn_like(clean_full)

                noisy1 = _extract_patches(
                    noisy_full, top1, left1, int(patch_size)
                )
                noisy2 = _extract_patches(
                    noisy_full, top2, left2, int(patch_size)
                )
                noisy_full1 = noisy_full
                noisy_full2 = noisy_full

            else:
                if self.global_conditioning or legacy is not None:
                    # Each OPA view receives an independent full-field noise
                    # realization.  Its local crop and global context therefore
                    # come from the same noisy MRI while the two views remain
                    # independent and share sigma and coordinates.
                    noisy_full1 = clean_full + sigma * torch.randn_like(clean_full)
                    noisy_full2 = clean_full + sigma * torch.randn_like(clean_full)
                    noisy1 = _extract_patches(
                        noisy_full1, top1, left1, int(patch_size)
                    )
                    noisy2 = _extract_patches(
                        noisy_full2, top2, left2, int(patch_size)
                    )
                else:
                    # Preserve the established baseline RNG and patch-noise path.
                    noisy1 = clean1 + sigma * torch.randn_like(clean1)
                    noisy2 = clean2 + sigma * torch.randn_like(clean2)

        noisy_pair = torch.cat([noisy1, noisy2], dim=0)
        sigma_pair = torch.cat([sigma, sigma], dim=0)
        pos_pair = torch.cat([pos1, pos2], dim=0)
        labels_pair = (
            torch.cat([labels_pair_source, labels_pair_source], dim=0)
            if labels_pair_source is not None else None
        )
        # 将两个分支拼成一次网络前向，随后再按 pair_batch 拆开。
        net_kwargs = {}
        if self.global_conditioning:
            net_kwargs.update(
                full_noisy=torch.cat([noisy_full1, noisy_full2], dim=0),
                full_noisy_sigma=sigma_pair,
                patch_coords=torch.cat([
                    torch.stack([top1, left1], dim=1),
                    torch.stack([top2, left2], dim=1),
                ], dim=0),
            )
        if legacy is not None:
            aligned = []
            for full, top, left in ((noisy_full1, top1, left1), (noisy_full2, top2, left2)):
                context = legacy._build_global_context(clean_full, full, sigma)
                if context is not None:
                    aligned.append(_extract_patches(context, top, left, int(patch_size)))
            if aligned:
                pos_pair = torch.cat([pos_pair, torch.cat(aligned)], dim=1)
        if self.joint_context:
            net_kwargs['global_context'] = torch.cat([
                torch.nn.functional.adaptive_avg_pool2d(noisy_full1, (64, 64)),
                torch.nn.functional.adaptive_avg_pool2d(noisy_full2, (64, 64)),
            ], dim=0)
        denoised_pair = net(
            noisy_pair,
            sigma_pair,
            x_pos=pos_pair,
            class_labels=labels_pair,
            augment_labels=None,
            **net_kwargs,
        )
        D1 = denoised_pair[:pair_batch]
        D2 = denoised_pair[pair_batch:]
        # 两个视角都保留原始 clean-target EDM 监督，并对两者取平均。
        # 因此每张源图像的主损失尺度与 baseline 保持接近。
        edm_loss_1 = weight * (D1 - clean1).square()
        edm_loss_2 = weight * (D2 - clean2).square()
        edm_loss = 0.5 * (edm_loss_1 + edm_loss_2)
        training_stats.report('Loss/edm', edm_loss.detach())
        # lambda=0 即 paired-sampling control：双 patch 前向和主损失都保留，
        # 只关闭辅助一致性梯度，因此可与 lambda>0 版本公平比较。
        if self.lambda_overlap == 0:
            zero = edm_loss.detach().new_zeros([])
            training_stats.report('Loss/overlap_center_raw', zero)
            training_stats.report('Loss/overlap_center_raw_ratio', zero)
            training_stats.report('Loss/overlap_center_weighted', zero)
            training_stats.report('Loss/overlap_center_ratio', zero)
            return edm_loss
        if pair_geometry == 'identical':
            # 完全重合：整块都对应同一物理位置。
            D1_overlap, D2_overlap = D1, D2

            # 仅沿用变量名，实际没有几何上的内部/边界之分。
            D_interior, D_boundary = D1_overlap, D2_overlap

        else:
            # 原来的错位重叠分支。
            D1_overlap, D2_overlap = _overlap_views(
                D1, D2, horizontal, overlap
            )

            d1, d2 = _boundary_distances(
                horizontal,
                int(patch_size),
                overlap,
                images.device,
                images.dtype,
            )

            interior_is_1 = d1 >= d2

            D_interior = torch.where(
                interior_is_1, D1_overlap, D2_overlap
            )
            D_boundary = torch.where(
                interior_is_1, D2_overlap, D1_overlap
            )

        gt_exp = getattr(self, 'consistency_weight', 'uniform') == 'gt_exp'
        if gt_exp:
            confidence = gt_exp_weight(D1, D2, clean1)
            report_gt_exp_weights(confidence, sigma, self.lambda_overlap)
        elif getattr(self, 'spatial_weight_mode', 'distance') == 'uniform':
            # 只把空间权重设为1，保留 EDM 的噪声水平权重。
            confidence = torch.ones_like(D1_overlap[:, :1])

        else:
            # 原来的距离差权重。
            confidence_raw = (d1 - d2).abs()
            confidence_mean = confidence_raw.mean(
                dim=(1, 2, 3), keepdim=True
            )
            confidence = (
                confidence_raw / confidence_mean.clamp_min(1e-12)
            )
        # 新增开关不改变双 GT、噪声模式及损失归约；空间权重由配置选择。
        # getattr 兼容未保存 alignment_mode 的旧 loss 对象。
        if getattr(self, 'alignment_mode', 'directional') == 'directional':
            # 单向：Interior 作为停止梯度的参考，仅 Boundary 接受辅助梯度。
            aux_pixel = weight * confidence * (D_boundary - D_interior.detach()).square()
        else:
            # 双向：两侧均接受完整辅助梯度。
            aux_pixel = weight * confidence * (
                D_boundary - D_interior
            ).square()

        # 每个 pair 先在通道和 overlap 空间上求平均，再扩展为 loss map。training_loop 会对返回张量执行 loss.sum()，这种写法使 ratio
        # 可直接表示辅助项相对于平均 EDM loss 的实际强度。
        aux_per_pair = aux_pixel.mean(dim=(1, 2, 3), keepdim=True)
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

        if gt_exp:
            with torch.no_grad():
                original = (weight * (D1 - D2).square()).mean()
                training_stats.report('GT_OPA_UACD/original', original)
                training_stats.report('GT_OPA_UACD/lambda_eff_loss', self.lambda_overlap * aux_per_pair.mean() / original.clamp_min(1e-12))
                training_stats.report('GT_OPA_UACD/weighted', aux_per_pair.detach())
                training_stats.report('GT_OPA_UACD/weighted_over_edm', raw_ratio)
        return edm_loss + weighted_auxiliary
