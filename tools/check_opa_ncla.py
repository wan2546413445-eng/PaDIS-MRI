"""Check deployed EMA, channel pairing and patch routing on CPU."""
import gc
import pickle
import tempfile
from pathlib import Path
import torch
from training.networks import Patch_EDMPrecond as Baseline
from training.networks_ncla import Patch_EDMPrecond
from fuse_ncla import fuse
from verify_bss_lsc import verify


def main():
    torch.manual_seed(123)
    torch.set_num_threads(4)
    kw = dict(model_type="SongUNet", img_resolution=512, img_channels=4, out_channels=2, label_dim=0,
              model_channels=128, channel_mult=[2, 2, 2], dropout=.05)
    base = Baseline(**kw)
    heads = {k: b.num_heads for k, b in base.named_modules() if hasattr(b, 'num_heads')}
    print("baseline parameters", sum(p.numel() for p in base.parameters()))
    del base
    net = Patch_EDMPrecond(**kw, lsc_branches=3, balanced_lsc=True, lsc_scale_shift=True).eval()
    assert heads == {k: b.num_heads for k, b in net.named_modules() if hasattr(b, 'num_heads')}
    print("self-attention blocks", [k for k in heads if heads[k]])
    locations = [(k, b.ncla) for k, b in net.named_modules() if hasattr(b, 'ncla')]
    assert len(locations) == 1
    name, module = locations[0]
    calls = []
    def trace(layer, inputs, logits):
        weights = logits.sigmoid()
        assert torch.isfinite(weights).all()
        calls.append(tuple(weights.shape))
        print("refine", tuple(inputs[0].shape), calls[-1], weights.min().item(), weights.max().item())
    hook = module.refine.register_forward_hook(trace)
    def coarse_trace(layer, inputs, result):
        print("coarse", tuple(inputs[0].shape), tuple(result.shape))
    coarse_hook = module.coarse.register_forward_hook(coarse_trace)
    with torch.no_grad():
        for side in (16, 32, 64):
            x = torch.randn(1, 2, side, side)
            net(x, torch.ones(1), x_pos=torch.randn_like(x))
            assert len(calls) == int(side == 64)
    hook.remove()
    coarse_hook.remove()
    print(name, "training parameters", sum(p.numel() for p in net.parameters()))
    # Exercise nonzero difference kernels in the conversion.
    with torch.no_grad():
        for layer in net.modules():
            if hasattr(layer, 'coefficients'):
                for coeff in layer.coefficients.values():
                    coeff.normal_(std=.01)
    from training.patch_overlap_independent_loss import IndependentNoiseOverlapPatch_EDMLoss
    objective = IndependentNoiseOverlapPatch_EDMLoss(lambda_overlap=1.25, alignment_mode="symmetric",
                                                     pair_geometry="identical", spatial_weight_mode="uniform")
    # A CPU diagnostic with synthetic full slices, distinct from the server smoke.
    net.train()
    loss = objective(net, torch.randn(2, 2, 512, 512), 64, 512)
    loss.mean().backward()
    assert loss.isfinite().all()
    block = net.get_submodule(name)
    for key, param in block.named_parameters():
        if key.startswith(("ncla.", "affine.", "conv0.coefficients.")):
            assert param.grad is not None and param.grad.isfinite().all() and param.grad.any(), key
            print("synthetic paired loss gradient", key, param.grad.norm().item())
    net.zero_grad(set_to_none=True)
    net.eval()
    deployed = fuse(net)
    print("deployment parameters", sum(p.numel() for p in deployed.parameters()))
    with tempfile.TemporaryDirectory() as tmp:
        paths = [Path(tmp)/n for n in ('training.pkl', 'deployment.pkl')]
        for path, model in zip(paths, (net, deployed)):
            with path.open('wb') as stream:
                pickle.dump(dict(ema=model), stream)
        del net, deployed, model
        gc.collect()
        verify(*paths)


if __name__ == '__main__':
    main()
