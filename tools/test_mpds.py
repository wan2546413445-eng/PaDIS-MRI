"""CPU-only MPDS regression tests. No data, optimizer or distributed initialization."""
import json
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from click.testing import CliRunner
from torch.nn.functional import conv2d

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'train/padis-mri'), str(ROOT)]
import dnnlib
from train_mpds import main
from training.patch_loss import Patch_EDMLoss
from training.patch_mpds_loss import MPDS_EDMLoss, mpds_energy
from training.patch_overlap_independent_loss import IndependentNoiseOverlapPatch_EDMLoss


def cli(tmp):
    env = dict(os.environ, RESULT_ROOT=str(tmp), DATA_DIR=str(tmp / 'data'),
               GPU='0', DURATION_MIMG='1.016', MPDS_BETA='0.5')
    text = subprocess.check_output(['bash', 'bash/run_codip_mpds.sh'], cwd=ROOT,
                                   text=True, env=env)
    cfg = json.JSONDecoder().raw_decode(text[text.index('{'):])[0]
    folder = Path(cfg['run_dir'])
    assert not folder.exists() and folder.name.startswith('00000-')
    assert 'lam1p25_beta0p5_1016kimg' in folder.name
    assert cfg['total_kimg'] == 1016 and cfg['patch_probs'] == [.2, .3, .5]
    assert not cfg['progressive'] and cfg['patch_list'] == [16, 32, 64]
    net = cfg['network_kwargs']
    assert net['balanced_lsc'] and net['lsc_scale_shift'] and net['lsc_branches'] == 3
    assert not net.get('ms_ncdc') and net['model_channels'] == 128
    assert cfg['loss_kwargs']['mpds_beta'] == .5
    runner = CliRunner()
    args = ['--dry-run', '--data', env['DATA_DIR'], '--outdir', str(folder.parent.parent)]
    for bad in ['-1', 'nan', 'inf', '-inf']:
        res = runner.invoke(main, args + ['--mpds-beta=' + bad])
        assert res.exit_code == 2 and 'nonnegative' in res.output
    folder.mkdir(parents=True)
    state = folder / 'training-state-001016.pt'
    ema = folder / 'network-snapshot-001016.pkl'
    options = folder / 'training_options.json'
    options.write_text(json.dumps(cfg))
    state.write_bytes(b'path test only')
    resume = args + ['--resume', str(state), '--duration', '5']
    assert runner.invoke(main, resume).exit_code == 2
    loss = dnnlib.util.construct_class_by_name(**cfg['loss_kwargs'])
    assert isinstance(loss, Patch_EDMLoss)
    ema.write_bytes(pickle.dumps(dict(loss_fn=loss)))
    restored = pickle.loads(ema.read_bytes())['loss_fn']
    assert restored.mpds_beta == .5
    res = runner.invoke(main, resume)
    assert res.exit_code == 0, res.output
    new = json.JSONDecoder().raw_decode(res.output[res.output.index('{'):])[0]
    assert new['resume_pkl'] == str(ema) and new['resume_state_dump'] == str(state)
    assert new['resume_kimg'] == 1016 and new['total_kimg'] == 5000
    assert '5000kimg' in new['run_dir'] and new['run_dir'] != cfg['run_dir']
    assert runner.invoke(main, resume + ['--mpds-beta=0']).exit_code == 2
    assert runner.invoke(main, resume[:-1] + ['4']).exit_code == 2
    result = runner.invoke(main, args + ['--duration', '1.016'])
    assert '00001-CoDiP' in result.output
    default = runner.invoke(main, args)
    assert default.exit_code == 0 and 'beta0p5_5000kimg' in default.output
    cfg['network_kwargs']['ms_ncdc'] = True
    options.write_text(json.dumps(cfg))
    assert runner.invoke(main, resume).exit_code == 2
    print('PASS CLI, beta validation, persistence, numbering, 1016 -> 5000 resume guards')
    return restored


def run(loss, size, images):
    torch.manual_seed(123)
    gain = torch.tensor(.74, requires_grad=True)
    calls = []

    def net(x, sigma, x_pos, **kwargs):
        calls.append(sigma)
        if size == 64:
            assert torch.equal(x_pos[:2], x_pos[2:]) and torch.equal(sigma[:2], sigma[2:])
            assert not torch.equal(x[:2], x[2:])
        return gain * x + x_pos

    value = loss(net, images, size, 128)
    grad, = torch.autograd.grad(value.sum(), gain)
    assert len(calls) == 1
    return value.detach(), grad, torch.get_rng_state()


def compare(loss):
    orig = IndependentNoiseOverlapPatch_EDMLoss(lambda_overlap=1.25, alignment_mode='symmetric',
                                               pair_geometry='identical', spatial_weight_mode='uniform')
    images = torch.randn(2, 2, 128, 128)
    for size in (16, 32, 64):
        ref = run(orig, size, images)
        for fn in [MPDS_EDMLoss(mpds_beta=0), loss]:
            got = run(fn, size, images)
            assert torch.equal(got[2], ref[2])
            if size != 64 or fn.mpds_beta == 0:
                assert all(torch.equal(x, y) for x, y in zip(got, ref))
        print('PASS P%d baseline loss/gradient, RNG and call count' % size)


def energy_test(loss):
    i, j = torch.meshgrid(torch.arange(64), torch.arange(64), indexing='ij')
    zero = torch.zeros(2, 2, 64, 64, dtype=torch.float64)
    for e in [zero + 3, zero + 2*i - 3*j + 1]:
        assert mpds_energy(e, e, zero).count_nonzero() == 0
    e = torch.randn_like(zero)
    assert mpds_energy(e, -e, zero).count_nonzero() == 0
    e.zero_()
    e[0, 0, 31, 32] = 1
    e[1, 1, 0, 0] = -3
    d = torch.cat([e, e]).requires_grad_()
    sigmas = []

    def predict(x, sigma, **kwargs):
        sigmas.append(sigma[:2])
        return d

    def evaluate(fn):
        torch.manual_seed(123)
        return fn(predict, torch.zeros(2, 2, 128, 128, dtype=e.dtype), 64, 128)

    delta = evaluate(loss) - evaluate(MPDS_EDMLoss(mpds_beta=0))
    sigma = sigmas[0]
    assert sigma[0] != sigma[1] and torch.equal(sigma, sigmas[1])
    kernels = e.new_zeros(4, 1, 3, 3)
    for k, (y, x) in enumerate([(1, 0), (0, 1), (1, 1), (1, -1)]):
        kernels[k, 0, 1, 1] = -2
        kernels[k, 0, 1+y, 1+x] = kernels[k, 0, 1-y, 1-x] = 1
    ref = conv2d(e.reshape(-1, 1, 64, 64), kernels).square().reshape(2, -1).mean(1) / 6
    weight = (sigma.square() + .25) / (.5 * sigma).square()
    expected = .5 * weight * ref.view(2, 1, 1, 1)
    torch.testing.assert_close(delta, expected.expand_as(e), rtol=1e-9, atol=1e-12)
    grad, = torch.autograd.grad(delta.sum(), d)
    assert torch.equal(grad[:2], grad[2:]) and torch.isfinite(grad).all()
    assert (grad.flatten(1).norm(dim=1) > 0).all() and (delta > 0).all()
    print('PASS constant/linear/cancelling errors, curvature, equal finite gradients')
    print('PASS independent convolution reference, sigma', sigma.flatten().tolist(),
          'per-pair added', expected.flatten().tolist())


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.manual_seed(123)
    print('CPU', sys.version.split()[0], 'PyTorch', torch.__version__)
    with tempfile.TemporaryDirectory() as temp:
        model_loss = cli(Path(temp))
        compare(model_loss)
        energy_test(model_loss)
