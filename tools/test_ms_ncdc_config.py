"""Run the actual shell argv and Click configuration, replacing distributed and trainer only."""
import json
import os
import subprocess
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)
    (path/'noisy.pt').write_bytes(b'x')
    runner = path/'torchrun'
    runner.write_text("""#!/usr/bin/env python
import sys,runpy,types
from unittest.mock import Mock
sys.modules['torch_utils.distributed']=types.SimpleNamespace(
    init=lambda:None, get_rank=lambda:0, get_world_size=lambda:1,print0=print)
sys.modules['training.training_loop']=types.SimpleNamespace(training_loop=Mock())
sys.argv=sys.argv[3:]
runpy.run_path(sys.argv[0],run_name='__main__')
sys.modules['training.training_loop'].training_loop.assert_called_once()
""")
    runner.chmod(0o755)
    for script,enabled in [('bss_lsc',False),('ms_ncdc',True)]:
        out=path/script
        env=dict(os.environ,PATH=tmp+os.pathsep+os.environ['PATH'],DATA_DIR=tmp,
                 RESULT_ROOT=str(out),DURATION_MIMG='5',CUDA_VISIBLE_DEVICES='')
        subprocess.run(['bash',f'bash/run_{script}_opa.sh','train'],cwd=root,env=env,check=True)
        config=json.loads(next(out.rglob('training_options.json')).read_text())
        n=config['network_kwargs']
        assert n.get('ms_ncdc',False)==enabled
        assert n['model_channels']==128 and n['channel_mult']==[2,2,2]
        assert config['total_kimg']==5000 and config['batch_size']==4 and config['batch_gpu']==1
        if not enabled:
            base=config
        else:
            assert config['loss_kwargs']==base['loss_kwargs']
            assert n==dict(base['network_kwargs'],ms_ncdc=True)
    print('PASS: CLI + training_options.json; distributed init and training loop mocked')
