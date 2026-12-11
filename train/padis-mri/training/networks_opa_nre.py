"""OPA-NRE. F4 estimator and inner() copied verbatim from the standalone F4 source."""
import torch
from torch import nn
from torch.nn import functional as F
from torch_utils import persistence, training_stats
from training.networks import Patch_EDMPrecond

DIRECTIONS = [(0,1),(1,0)]
HALO = 7
ARCH = 'NRE_F4_central_xy_v1'
def inner(x, halo=HALO):
    return x[...,halo:-halo,halo:-halo] if halo else x


@persistence.persistent_class
class NoiseResponseEstimator(nn.Module):
    """Fully convolutional: output 4 signed normalized noise responses.
    Channel order: real x, real y, imaginary x, imaginary y.
    Calling predict_response(z,sigma) returns actual-scale H(n) estimate.
    """
    def __init__(self, width=32, sigma_data=.5):
        super().__init__()
        self.width = width
        self.sigma_data = sigma_data
        kernels=[]
        # Fixed signed central first differences (cross-correlation).
        # No second-order or diagonal kernels. Each kernel norm is sqrt(2).
        for dy,dx in DIRECTIONS:
            k=torch.zeros(3,3)
            k[1+dy,1+dx]=1
            k[1-dy,1-dx]=-1
            kernels.append(k)
        k=torch.stack(kernels)[:,None].repeat(2,1,1,1)
        self.register_buffer('kernels',k)
        self.register_buffer('norms',k.square().sum((1,2,3)).sqrt().view(1,4,1,1))
        self.stem=nn.Conv2d(7,width,3,padding=1)
        self.blocks=nn.ModuleList([nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,width,3,padding=1)) for _ in range(2)])
        self.head=nn.Conv2d(width,4,3,padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def response(self,x):
        return F.conv2d(x,self.kernels,padding=1,groups=2)

    def forward(self,z,sigma):
        sigma=sigma.reshape(-1,1,1,1).to(z)
        ci=(sigma.square()+self.sigma_data**2).rsqrt()
        r=self.response(z)/self.norms
        s=(sigma.log()/4).expand(-1,1,*z.shape[-2:])
        h=F.silu(self.stem(torch.cat((ci*z,ci*r,s),dim=1)))
        for block in self.blocks:
            h=h+block(h)
        return self.head(h)

    def predict_response(self,z,sigma):
        return self(z,sigma)*sigma.reshape(-1,1,1,1).to(z)*self.norms


    def predict_patch_condition(self,z,sigma):
        """Actual-scale signed condition [B,4,64,64] from a 78x78 noisy tile.
        Use the same noise realization as the central PaDIS input. No detach:
        callers decide whether input gradients are required (e.g. DPS).
        """
        if z.ndim != 4 or z.shape[1:] != (2,64+2*HALO,64+2*HALO):
            raise ValueError('Expected [B,2,78,78] noisy tile with halo')
        return inner(self.predict_response(z,sigma))


def tiles(field, coords):
    """Padded-field (row,col) starts. Outside the entire field extend its zero border."""
    d = torch.arange(-HALO, 64+HALO, device=field.device)
    rows = coords[:, 0, None, None] + d[:, None]
    cols = coords[:, 1, None, None] + d
    h, w = field.shape[-2:]
    valid = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    batch = torch.arange(len(field), device=field.device)[:, None, None]
    values = field.permute(0, 2, 3, 1)[batch, rows.clamp(0,h-1), cols.clamp(0,w-1)]
    return values.permute(0, 3, 1, 2).masked_fill(~valid[:,None], 0)


def paired_tiles(clean, top, left, z, sigma):
    context = tiles(clean, torch.stack((top, left), 1)).repeat(2,1,1,1)
    # Only sample the ring. The original independent OPA centers are authoritative.
    for strip in (context[:,:,:7], context[:,:,-7:],
                  context[:,:,7:-7,:7], context[:,:,7:-7,-7:]):
        strip.add_(sigma * torch.randn_like(strip))
    inner(context).copy_(z)
    return context


def single_tiles(clean, top, left, z, sigma):
    """One independent ring per source; the existing noisy centre is authoritative."""
    context = tiles(clean, torch.stack((top, left), 1))
    for strip in (context[:,:,:HALO], context[:,:,-HALO:],
                  context[:,:,HALO:-HALO,:HALO], context[:,:,HALO:-HALO,-HALO:]):
        strip.add_(sigma * torch.randn_like(strip))
    inner(context).copy_(z)
    return context


@persistence.persistent_class
class OPANRE(Patch_EDMPrecond):
    uses_nre = True

    def __init__(self, nre_checkpoint, nre_mode, nre_sigma_max, img_channels,
                 out_channels, model_type, **kwargs):
        if (img_channels, out_channels, model_type) != (4, 2, 'SongUNet'):
            raise ValueError('Expected 2 MRI + 2 position channels and SongUNet')
        if nre_mode not in ('all','active') or not 0 < nre_sigma_max < float('inf'):
            raise ValueError('Invalid NRE configuration')
        super().__init__(img_channels=8, out_channels=2, model_type=model_type, **kwargs)
        self.nre_mode = nre_mode
        self.nre_sigma_max = nre_sigma_max
        # Trusted local training state includes numpy RNG metadata.
        state = torch.load(nre_checkpoint, map_location='cpu', weights_only=False)
        cfg = state['config']
        if (state['architecture'], cfg['width'], cfg['patch'], cfg['sigma_data']) != (ARCH,32,64,.5):
            raise ValueError('Expected F4 C32 P64 sigma_data=0.5')
        if cfg.get('tail_fraction') != 0.2:
            raise ValueError('Expected Tail20 config.tail_fraction=0.2')
        self.nre = NoiseResponseEstimator()
        for key in ('kernels','norms'):
            torch.testing.assert_close(state['model'][key], getattr(self.nre,key), atol=0, rtol=0)
        self.nre.load_state_dict(state['model'], strict=True)
        self.nre.eval().requires_grad_(False)
        self.frozen_count = sum(p.numel() for p in self.nre.parameters())
        count = sum(p.numel() for p in self.model.parameters())
        print(f'NRE-{nre_mode.title()} sigma_max={nre_sigma_max} source={nre_checkpoint} '
              f'step={state.get("step")} tail_fraction={cfg.get("tail_fraction")} '
              f'SongUNet 8->2 trainable={count} frozen={self.frozen_count} total={count+self.frozen_count}')

    def train(self, mode=True):
        super().train(mode)
        self.nre.eval()
        return self

    def requires_grad_(self, requires_grad=True):
        self.model.requires_grad_(requires_grad)
        self.nre.requires_grad_(False)
        return self

    def condition(self, x, sigma, halo):
        b, _, h, w = x.shape
        result = x.new_zeros((b,4,h,w), dtype=torch.float32)
        if self.training:
            if self.nre.training or any(p.requires_grad for p in self.nre.parameters()):
                raise RuntimeError('NRE must stay frozen')
            training_stats.report('NRE/frozen_parameter_count', self.frozen_count)
        if (h,w) != (64,64):
            if self.training:
                training_stats.report('NRE/active_fraction', result[:,0,0,0])
            return result
        if halo is None or halo.shape != (b,2,78,78):
            raise ValueError('P64 requires aligned noisy halo [B,2,78,78]')
        s = sigma.float().reshape(-1).expand(b)
        mask = torch.ones_like(s,dtype=torch.bool) if self.nre_mode == 'all' else s <= self.nre_sigma_max
        idx = torch.arange(b, device=x.device) if self.nre_mode == 'all' else mask.nonzero().flatten()
        if idx.numel():
            active = self.nre.predict_patch_condition(halo.float()[idx], s[idx])
            result = result.index_copy(0, idx, active)
            if self.training:
                training_stats.report('NRE/condition_rms', active.square().mean().sqrt())
                training_stats.report('NRE/condition_abs_mean', active.abs().mean())
                training_stats.report('NRE/condition_abs_max', active.abs().amax())
                low = s[idx] <= .01
                training_stats.report('NRE/low_sigma_rms', active.square().mean((1,2,3)).sqrt()[low])
        if self.training:
            training_stats.report('NRE/active_fraction', mask.float())
            training_stats.report('NRE/active_fraction_p64', mask.float())
            if not torch.isfinite(result).all():
                raise FloatingPointError('Nonfinite NRE condition')
        return result

    def forward(self, x, sigma, x_pos=None, class_labels=None, nre_halo=None, **kwargs):
        c = self.condition(x, sigma, nre_halo)
        return super().forward(x, sigma, torch.cat((x_pos,c),1), class_labels, **kwargs)
