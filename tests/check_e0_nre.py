"""Single-view E0-NRE checks; run in the PaDIS-MRI project root.
No dataset access, optimizer updates, or experiment output. Synthetic F4 if no checkpoint.
"""
import argparse
import math
import pickle
import sys
import tempfile
from pathlib import Path

import torch
from torch import nn

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / 'train/padis-mri')]
from training.patch_loss import Patch_EDMLoss
from training.patch_loss_nre import SinglePatchNRE_EDMLoss
from training.networks_opa_nre import OPANRE, NoiseResponseEstimator, ARCH, inner, tiles


class Probe(nn.Module):
    """Observe the exact inputs to one denoising call; ignore the extra condition."""
    uses_nre = True

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x, sigma, x_pos, class_labels=None, augment_labels=None, nre_halo=None):
        self.calls.append((x, sigma, x_pos, class_labels, nre_halo))
        return x * .25


def check_sampling(device):
    # Compare to the actual original single Patch loss with reset RNG. No U-Net
    # randomness is involved. Check square and non-square padded fields and edges.
    for shape in [(3,2,128,128), (2,2,64,64), (2,2,80,96)]:
        images = torch.randn(*shape, device=device)
        labels = torch.zeros(shape[0], 0, device=device)
        old, new = Patch_EDMLoss(), SinglePatchNRE_EDMLoss()
        for p in (16,32,64):
            a, b = Probe(), Probe()
            torch.manual_seed(123)
            la = old(a, images, p, shape[2], labels)
            torch.manual_seed(123)
            lb = new(b, images, p, shape[2], labels)
            assert len(a.calls) == len(b.calls) == 1
            za, sa, pa, ca, _ = a.calls[0]
            zb, sb, pb, cb, halo = b.calls[0]
            assert zb.shape == (shape[0],2,p,p)
            for x,y in ((za,zb),(sa,sb),(pa,pb),(ca,cb),(la,lb)):
                torch.testing.assert_close(x,y,rtol=0,atol=0)
            if p == 64:
                assert halo.shape == (shape[0],2,78,78)
                assert torch.equal(inner(halo), zb)
                left = ((pb[:,0,0,0]+1)*.5*(shape[2]-1)).round().long()
                top = ((pb[:,1,0,0]+1)*.5*(shape[2]-1)).round().long()
                context = tiles(images, torch.stack((top,left),1))
                # Ring is noisy, and centre corresponds to the identical clean crop.
                assert not torch.equal(halo[:,:,:7], context[:,:,:7])
                torch.testing.assert_close(lb, ((sb**2+.25)/(sb*.5)**2) * (zb*.25-inner(context)).square())
            else:
                assert halo is None
            print('PASS exact E0 geometry/sigma/noise/loss and one forward',shape,p)
    print('PASS single-view sampling; no paired input or OPA loss')


def check_model(a, folder):
    dev = a.device
    path = a.checkpoint
    if path is None:
        ref = NoiseResponseEstimator()
        torch.nn.init.normal_(ref.head.weight, std=.025)
        path = folder / 'synthetic_f4.pt'
        torch.save(dict(architecture=ARCH, config=dict(width=32, patch=64,
                         sigma_data=.5, tail_fraction=.2), model=ref.state_dict()), path)
        print('Synthetic F4, not trained Tail20')
    kw = dict(img_resolution=512,img_channels=4,out_channels=2,model_type='SongUNet',
              model_channels=128,channel_mult=[2,2,2],dropout=.05,
              embedding_type='positional',encoder_type='standard',decoder_type='standard',
              channel_mult_noise=1,resample_filter=[1,1])
    if a.small:
        kw.update(model_channels=32,num_blocks=1)
    net = OPANRE(nre_checkpoint=str(path), nre_mode='all', nre_sigma_max=.3, **kw).to(dev)
    net.train().requires_grad_(True)
    frozen = {k:v.detach().clone() for k,v in net.nre.state_dict().items()}
    assert not net.nre.training and not any(p.requires_grad for p in net.nre.parameters())
    captures = []
    def pre(module, args):
        captures.append(args[0].detach())
    hook = net.model.register_forward_pre_hook(pre)
    loss = SinglePatchNRE_EDMLoss(P_mean=math.log(.1),P_std=0)
    cases = [('all',16,.1),('all',32,.1),('all',64,1.),('active',64,1.),('active',64,.1)]
    for mode,p,s in cases:
        net.nre_mode = mode
        loss.P_mean = math.log(s)
        images = torch.randn(1,2,512,512,device=dev)
        captures.clear()
        net.zero_grad(set_to_none=True)
        value = loss(net,images,p,512).mean()
        value.backward()
        assert len(captures)==1 and captures[0].shape==(1,8,p,p)
        condition = captures[0][:,4:]
        if p != 64 or mode=='active' and s>.3:
            assert not condition.count_nonzero()
        else:
            assert condition.count_nonzero() > 0
        assert value.isfinite() and all(t.grad is None for t in net.nre.parameters())
        assert all(t.grad is not None and t.grad.isfinite().all() for t in net.model.parameters())
        print('PASS E0-NRE forward/backward',mode,p,s,value.item())
    hook.remove()
    for k,v in net.nre.state_dict().items():
        torch.testing.assert_close(v,frozen[k],rtol=0,atol=0)
    net.eval().requires_grad_(False)
    field = torch.randn(1,2,128,128,device=dev,requires_grad=True)
    h = tiles(field,torch.tensor([[24,24]],device=dev))
    sig = torch.tensor([.1],device=dev)
    pos = torch.zeros_like(inner(h))
    before = net(inner(h),sig,x_pos=pos,nre_halo=h)
    grad = torch.autograd.grad(before.sum(),field)[0]
    assert grad.isfinite().all() and grad[:,:,:24].abs().sum()>0
    print('PASS input gradient through frozen halo')
    with (folder/'snapshot.pkl').open('wb') as f:
        pickle.dump(dict(ema=net,loss_fn=loss),f)
    if a.checkpoint is None:
        Path(path).unlink()
    del net
    with (folder/'snapshot.pkl').open('rb') as f:
        obj=pickle.load(f)
    assert isinstance(obj['loss_fn'],Patch_EDMLoss)
    assert obj['ema'].nre_mode=='active'
    torch.testing.assert_close(before.detach(),obj['ema'](inner(h),sig,x_pos=pos,nre_halo=h).detach(),rtol=0,atol=0)
    print('PASS E0-NRE snapshot reload without source checkpoint')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cpu')
    p.add_argument('--checkpoint')
    p.add_argument('--small',action='store_true')
    p.add_argument('--sampling-only',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(123)
    check_sampling(a.device)
    if not a.sampling_only:
        # Local scratch only; never creates experiment files.
        with tempfile.TemporaryDirectory() as d:
            check_model(a,Path(d))
