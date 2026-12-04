"""Fuse all BSS kernels, preserve NSTA, strict load. Deployment only."""
import argparse, copy, os, pickle
from pathlib import Path
import torch
from training.networks_nsta import Patch_EDMPrecond

@torch.no_grad()
def fuse(ema):
    kwargs = dict(ema.init_kwargs)
    if kwargs.pop('lsc_branches', None) != 3 or not kwargs.pop('balanced_lsc', False) or not kwargs.get('lsc_scale_shift'):
        raise ValueError('Expected original BSS-LSC training EMA')
    kwargs['nsta'] = hasattr(ema.model, 'nsta')
    with torch.random.fork_rng(devices=[]):
        deployed = Patch_EDMPrecond(*ema.init_args, **kwargs).eval().requires_grad_(False)
    deployed.to(next(ema.parameters()).device)
    state = dict(ema.state_dict())
    changed = 0
    for name, layer in ema.named_modules():
        if hasattr(layer, 'difference_kernel'):
            state[name+'.weight'] = layer.effective_weight()
            for key in layer.coefficients:
                del state[f'{name}.coefficients.{key}']
            changed += 1
    if changed != 27:
        raise ValueError(f'Expected 27 BSS layers, got {changed}')
    deployed.load_state_dict(state, strict=True)
    for key, value in ema.state_dict().items():
        if '.nsta.' in key:
            torch.testing.assert_close(deployed.state_dict()[key], value, rtol=0, atol=0)
    return deployed

def main():
    p=argparse.ArgumentParser(); p.add_argument('snapshot',type=Path); p.add_argument('output',type=Path); args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    with args.snapshot.open('rb') as f: payload=pickle.load(f)
    payload['ema']=fuse(payload['ema'].cpu()); payload['lsc_deployment_only']=True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as f: pickle.dump(payload,f)
    print(args.output)
if __name__=='__main__': main()
