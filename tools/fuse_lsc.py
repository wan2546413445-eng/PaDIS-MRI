"""Convert a PaDIS EMA snapshot into a strict baseline-topology DPS snapshot."""
import argparse
import os
import pickle
import tempfile
from pathlib import Path

import torch
from training.networks import Patch_EDMPrecond


@torch.no_grad()
def fuse(ema):
    if any(hasattr(layer, 'ms_out') for layer in ema.modules()):
        raise ValueError('Dynamic MS-NCDC cannot be statically fused. Use the original EMA snapshot.')
    kwargs = dict(ema.init_kwargs)
    branches = kwargs.pop("lsc_branches", 0)
    if branches not in (3, 4, 5, 6):
        raise ValueError("Expected an unfused LSC EMA")
    # Only remove the training-time kernel parameterization. Keep lsc_scale_shift
    # in the deployment constructor so strict loading restores every EMA affine.
    if kwargs.pop("balanced_lsc", False):
        if branches != 3 or not kwargs.get("lsc_scale_shift"):
            raise ValueError("Invalid BSS-LSC EMA configuration")
    if kwargs.get("decoder_cga"):
        if branches != 3 or sum(name.endswith(".cga") for name, _ in ema.named_modules()) != 2:
            raise ValueError("Expected LSC3 and both decoder CGAs in the EMA")
        kwargs["decoder_cga"] = True
    if kwargs.get('sdd_pair'):
        from tools.pair_fusion import fuse_pair
        kwargs.update(pair_deploy=True, pair_version=1)
        plain = Patch_EDMPrecond(*ema.init_args, **kwargs).eval().requires_grad_(False)
        return fuse_pair(ema, plain)
    plain = Patch_EDMPrecond(*ema.init_args, **kwargs).eval().requires_grad_(False)
    state = dict(ema.state_dict())
    changed = 0
    for name, layer in ema.named_modules():
        if hasattr(layer, "difference_kernel"):
            state[name + ".weight"] = layer.effective_weight()
            for key in layer.coefficients:
                del state[f"{name}.coefficients.{key}"]
            changed += 1
    if changed != 27:
        raise ValueError(f"Expected 27 LSC layers, found {changed}")
    plain.load_state_dict(state, strict=True)
    if kwargs.get('sdd'):
        assert plain.model.sdd_routes == ema.model.sdd_routes
        top = list(plain.model.sdd_routes)[-5:]
        assert plain.model.dec[top[3]].norm0.num_groups == 24
    return plain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    with args.snapshot.open("rb") as src:
        payload = pickle.load(src)
    payload["ema"] = fuse(payload["ema"])
    payload["lsc_deployment_only"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent) as tmp:
        pickle.dump(payload, tmp)
        tmp.flush()
        if getattr(payload['ema'].model, 'sdd_pair', False):
            tmp.seek(0)
            restored = pickle.load(tmp)['ema']
            if not restored.model.pair_deploy or restored.model.sdd_routes != payload['ema'].model.sdd_routes:
                raise ValueError('Deployment layout failed round trip')
            restored.load_state_dict(payload['ema'].state_dict(), strict=True)
        os.link(tmp.name, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
