"""CPU-only checks of the real resume guards and complete parameter graph."""
import ast
import copy
from pathlib import Path
import sys
import torch
from check import read


def resume_guard(net, pair):
    source = Path(__file__).resolve().parents[2]/'train/padis-mri/training/training_loop.py'
    node = next(n for n in ast.walk(ast.parse(source.read_text()))
                if isinstance(n, ast.FunctionDef) and n.name == 'check_pair')
    ns = dict(net=net, pair=pair)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), ns)
    return ns['check_pair']


if __name__ == '__main__':
    root = Path(sys.argv[1])
    net = read(root/'pair.pkl')
    guard = resume_guard(net, True)
    guard(net)
    ema = copy.deepcopy(net)
    ema.load_state_dict(net.state_dict(), strict=True)
    assert set(dict(ema.named_parameters())) == set(dict(net.named_parameters()))
    del ema
    for other in sys.argv[2:]:
        try:
            guard(read(other))
        except ValueError:
            print('rejected', Path(other).name)
        else:
            raise AssertionError(other)
    torch.manual_seed(123)
    net.requires_grad_(True)
    x = torch.randn(1,2,16,16)
    out = net(x, torch.tensor([.25]), x_pos=torch.randn_like(x))
    grads = torch.autograd.grad(out, tuple(net.parameters()), torch.randn_like(out))
    assert all(torch.isfinite(g).all() for g in grads)
    print('PASS strict copy, same-version guard and autograd graph, tensors',len(grads))
