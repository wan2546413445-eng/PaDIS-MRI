"""Create a frozen deployment snapshot with compact learned differential bases."""
import argparse
import os
import pickle
import tempfile
from pathlib import Path


def layers(net):
    result = [(name, m) for name, m in net.named_modules() if hasattr(m, 'noise_affine')]
    if len(result) != 27:
        raise ValueError(f'Expected 27 NA-LSC blocks, found {len(result)}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    args = parser.parse_args()
    with args.snapshot.open('rb') as stream:
        payload = pickle.load(stream)
    net = payload['ema']
    if payload.get('lsc_deployment_only'):
        parser.error('Supply the original EMA snapshot')
    layers(net)
    net.eval().requires_grad_(False)
    net.na_deployed = True
    output = args.snapshot.with_name(args.snapshot.stem + '-na-deploy.pkl')
    with tempfile.NamedTemporaryFile(dir=output.parent) as stream:
        pickle.dump(dict(ema=net, lsc_deployment_only=True), stream)
        stream.flush()
        os.link(stream.name, output)
    params = list(net.parameters())
    buffers = list(net.buffers())
    print(dict(output=str(output), file_bytes=output.stat().st_size, learnable=0,
               frozen=sum(p.numel() for p in params), buffer_elements=sum(p.numel() for p in buffers),
               persistent_buffer_elements=sum(b.numel() for n,b in net.named_buffers() if n in net.state_dict()),
               resident_tensor_bytes=sum(p.numel()*p.element_size() for p in params+buffers)))


if __name__ == '__main__':
    main()
