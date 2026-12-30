"""SDD-Pair v1: remove the training representation before posterior use."""
import torch
from training.networks import pair_expand


def expand_pair(block):
    if not (block.pair_train and block.norm0.num_groups == 24 and block.norm1.num_groups == 32):
        raise ValueError('Unexpected B3 layout')
    w, b = block.conv0.kernels()
    out = {'conv0.weight': w, 'conv0.bias': b, 'conv1.bias': block.conv1.bias}
    for key in ('weight', 'bias'):
        out['norm1.' + key] = pair_expand(getattr(block.norm1, key))
        scale, shift = getattr(block.affine, key).split(192)
        out['affine.' + key] = torch.cat([pair_expand(scale), pair_expand(shift)])
    free, v = block.conv1.weight.split([128, 64], dim=1)
    out['conv1.weight'] = torch.cat((free, torch.stack((v, -v), 2).flatten(1, 2)), 1)
    return out


@torch.no_grad()
def fuse_pair(ema, plain):
    if ema.model.pair_deploy or ema.model.pair_version != 1 or not plain.model.pair_deploy:
        raise ValueError('Expected SDD-Pair v1 training to deployment')
    if ema.model.sdd_routes != plain.model.sdd_routes:
        raise ValueError('Decoder routes differ')
    state = dict(ema.state_dict())
    normal, special = [], []
    for name, block in ema.named_modules():
        if not name.endswith(tuple('_block%d' % i for i in range(5))) or not name.startswith(('model.enc.', 'model.dec.')):
            continue
        prefix = name + '.'
        if block.pair_train:
            special.append(name)
            for key in list(state):
                if key.startswith(prefix+'conv0.'):
                    del state[key]
            state.update({prefix+k: v for k, v in expand_pair(block).items()})
        else:
            layer = block.conv0
            if set(layer.coefficients) != {'fdc', 'sdc'} or not layer.balanced_lsc:
                raise ValueError('Invalid NCDC at ' + name)
            state[prefix+'conv0.weight'] = layer.effective_weight()
            for k in layer.coefficients:
                del state[prefix+'conv0.coefficients.'+k]
            normal.append(name)
    if len(normal) != 26 or special != ['model.dec.' + list(ema.model.sdd_routes)[-2]]:
        raise ValueError((normal, special))
    plain.load_state_dict(state, strict=True)
    return plain
