"""E0-NRE: original single-view patch EDM, with a matched F4 halo at P64.

No OPA pair, no auxiliary loss. Patch geometry and coordinate convention follow
Patch_EDMLoss.pachify (the dataset is already padded by the training loop).
"""
import torch
from torch_utils import persistence, training_stats
from training.patch_loss import Patch_EDMLoss
from training.networks_opa_nre import single_tiles


@persistence.persistent_class
class SinglePatchNRE_EDMLoss(Patch_EDMLoss):
    def __call__(self, net, images, patch_size, resolution, labels=None, augment_pipe=None):
        if augment_pipe is not None:
            raise ValueError('E0-NRE requires --augment=0 for aligned halo')
        if not getattr(getattr(net, 'module', net), 'uses_nre', False):
            raise ValueError('E0-NRE requires an NRE-enabled network')
        p = int(patch_size)
        if p != 64:
            loss = super().__call__(net, images, p, resolution, labels, augment_pipe)
            training_stats.report('Loss/edm', loss.detach())
            return loss

        # Same random coordinate draws, same absolute XY convention and ordering
        # as Patch_EDMLoss.pachify(images, 64), including the full-size case.
        b, _, h, w = images.shape
        device = images.device
        if h < p or w < p:
            raise ValueError('Input field is smaller than the requested patch')
        if h == p and w == p:
            top = torch.zeros(b, dtype=torch.long, device=device)
            left = torch.zeros_like(top)
        else:
            top = torch.randint(0, h-p+1, (b,), device=device)
            left = torch.randint(0, w-p+1, (b,), device=device)
        axis = torch.arange(p, device=device)
        rows = top[:, None, None] + axis[None, :, None]
        cols = left[:, None, None] + axis[None, None, :]
        clean = images.permute(1,0,2,3)[:, torch.arange(b,device=device)[:,None,None], rows, cols].permute(1,0,2,3)
        x_pos = cols[:,None].expand(b,1,p,p)
        y_pos = rows[:,None].expand(b,1,p,p)
        pos = torch.cat(((x_pos/(h-1)-.5)*2., (y_pos/(h-1)-.5)*2.), dim=1)

        # Preserve the E0 sigma/weight/noise and clean-target supervision.
        sigma = (torch.randn([b,1,1,1],device=device)*self.P_std+self.P_mean).exp()
        weight = (sigma**2+self.sigma_data**2)/(sigma*self.sigma_data)**2
        z = clean + torch.randn_like(clean)*sigma
        # Only the four outer strips are additionally sampled. The centre is
        # copied bit-for-bit, never re-noised. One tile and one forward per source.
        halo = single_tiles(images, top, left, z, sigma)
        denoised = net(z, sigma, x_pos=pos, class_labels=labels,
                       augment_labels=None, nre_halo=halo)
        loss = weight*((denoised-clean)**2)
        training_stats.report('Loss/edm', loss.detach())
        return loss
