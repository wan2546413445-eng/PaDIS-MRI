"""Fold the EMA's three ECBSR-style branches; retain all inner residuals."""
import argparse
import os
import pickle
import tempfile
from pathlib import Path

import torch
from training.networks import Patch_EDMPrecond


@torch.no_grad()
def fuse(ema):
    kwargs = dict(ema.init_kwargs)
    if not kwargs.get('lsc_gr') or kwargs.get('gr_fused'):
        raise ValueError('Expected an unfused LSC-GR EMA')
    plain = Patch_EDMPrecond(*ema.init_args, **dict(kwargs, gr_fused=True)).eval().requires_grad_(False)
    state = dict(ema.state_dict())
    count = 0
    for name, layer in ema.named_modules():
        if hasattr(layer, 'effective_parameters'):
            state[name+'.weight'], state[name+'.bias'] = layer.effective_parameters()
            for key in layer.branches.state_dict():
                del state[name+'.branches.'+key]
            count += 1
    if count != 27 or sum(getattr(m, 'inner_residual', False) for m in plain.modules()) != count:
        raise ValueError('Expected 27 folded conv0 and 27 deployed inner residuals')
    plain.load_state_dict(state, strict=True)
    return plain


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error('Output already exists: '+str(args.output))
    with args.snapshot.open('rb') as f:
        payload = pickle.load(f)
    payload.update(ema=fuse(payload['ema']), lsc_deployment_only=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent) as tmp:
        pickle.dump(payload, tmp)
        tmp.flush()
        os.link(tmp.name, args.output)
    print(args.output)


if __name__ == '__main__':
    main()
