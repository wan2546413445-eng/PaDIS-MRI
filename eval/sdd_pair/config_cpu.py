"""Parse actual shell arguments through Click without initializing distributed training."""
import ast
from pathlib import Path
import shlex
import click
import dnnlib
import re
import os


root = Path(__file__).resolve().parents[2]
tree = ast.parse((root/'train/padis-mri/train_overlap.py').read_text())
tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
entry = next(n for n in tree.body if n.name == 'main')
entry.body = entry.body[:next(i for i,n in enumerate(entry.body)
                              if 'torch.multiprocessing.set_start_method' in ast.unparse(n))]
entry.body.append(ast.parse("return opts").body[0])
exec(compile(ast.fix_missing_locations(tree), '<click-only>', 'exec'))
script = (root/'bash/train_sdd_pair.sh').read_text().split('train_overlap.py',1)[1]
args = shlex.split(script.replace(chr(92)+chr(10),' ').replace('$duration','10')
                   .replace('$data',str(root)).replace('$root',str(root)).replace('${extra[@]}','--sdd-pair'))
opts = main.main(args, standalone_mode=False)
assert opts.sdd_pair and not opts.sdd
try:
    main.main(args + ['--sdd'], standalone_mode=False)
except click.UsageError as error:
    assert 'mutually exclusive' in str(error)
else:
    raise AssertionError('accepted both modes')
print('PASS shell flags parsed, SDD-Pair constraints and exclusion before distributed initialization')
