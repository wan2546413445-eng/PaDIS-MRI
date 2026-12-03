"""Convert a PaDIS EMA snapshot into a strict baseline-topology DPS snapshot."""
import argparse
import os
import pickle
import tempfile
from pathlib import Path

import torch
from training.networks_ncla import Patch_EDMPrecond


@torch.no_grad()
def fuse(ema):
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
    for key, value in ema.state_dict().items():
        if ".ncla." in key:
            torch.testing.assert_close(plain.state_dict()[key], value, rtol=0, atol=0)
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
        os.link(tmp.name, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
