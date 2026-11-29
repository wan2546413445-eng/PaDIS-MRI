"""CPU objective, gradient and RNG regression. Run from repository root."""
import sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'train/padis-mri')]
from training.patch_overlap_independent_loss import IndependentNoiseOverlapPatch_EDMLoss as Old
from training.patch_overlap_uacd_loss import UncertaintyAwareOverlapPatch_EDMLoss as New, gt_exp_weight

class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor([.7, .9]).reshape(1, 2, 1, 1))
        self.calls = 0

    def forward(self, x, sigma, **kwargs):
        self.calls += 1
        self.prediction = x * self.scale
        self.sigma = sigma
        return self.prediction

def evaluate(cls, mode, images, size, lam):
    net = Probe()
    fn = cls(lambda_overlap=lam, alignment_mode='symmetric', pair_geometry='identical',
             spatial_weight_mode='uniform', consistency_weight=mode)
    torch.manual_seed(123)
    loss = fn(net, images, size, images.shape[-1])
    grad, = torch.autograd.grad(loss.sum(), net.scale)
    return loss.detach(), grad, torch.random.get_rng_state(), net.calls

def test_gate():
    clean = torch.zeros(1, 2, 1, 3)
    a = torch.tensor([0., .1, 1.]).reshape(1,1,1,3).repeat(1,2,1,1).requires_grad_()
    b = -a
    w = gt_exp_weight(a,b,clean)
    u = a.detach().square().mean(1,keepdim=True)
    torch.testing.assert_close(w, torch.exp(-u/(u.mean((2,3),keepdim=True)+1e-12)))
    assert not w.requires_grad and w[0,0,0,0] == 1 and w[0,0,0,1] > w[0,0,0,2]
    torch.testing.assert_close(w,gt_exp_weight(b,a,clean),rtol=0,atol=0)
    torch.testing.assert_close(gt_exp_weight(clean,clean,clean),torch.ones_like(w))
    torch.testing.assert_close(w,gt_exp_weight(torch.cat([a,10*a]),torch.cat([b,10*b]),torch.cat([clean,clean]))[:1],rtol=0,atol=0)

def test():
    test_gate()
    images = torch.full((3,2,96,96), .2)
    for size in (16,32,64):
        for lam in (0.,2.25):
            ref = evaluate(Old,'uniform',images,size,lam)
            modes = ['uniform','gt_exp'] if size != 64 or lam == 0 else ['uniform']
            for mode in modes:
                obs = evaluate(New,mode,images,size,lam)
                for x,y in zip(obs[:3],ref[:3]):
                    torch.testing.assert_close(x,y,rtol=0,atol=0)
                assert obs[3] == ref[3]
    net = Probe()
    fn = New(lambda_overlap=2.25, alignment_mode='symmetric', pair_geometry='identical', spatial_weight_mode='uniform')
    torch.manual_seed(123)
    actual = fn(net,images,64,96)
    d1,d2=net.prediction.chunk(2)
    sig=net.sigma.chunk(2)[0]
    edm_w=(sig.square()+.25)/(.5*sig).square()
    u=((d1-.2).square()+(d2-.2).square()).mean(1,keepdim=True).detach()/2
    g=torch.exp(-u/(u.mean((2,3),keepdim=True)+1e-12))
    edm=edm_w*((d1-.2).square()+(d2-.2).square())/2
    expected=edm+2.25*(edm_w*g*(d1-d2).square()).mean((1,2,3),keepdim=True)
    torch.testing.assert_close(actual,expected)
    ag,=torch.autograd.grad(actual.mean(),net.prediction,retain_graph=True)
    eg,=torch.autograd.grad(expected.mean(),net.prediction)
    torch.testing.assert_close(ag,eg)
    assert ag.isfinite().all() and net.calls == 1
    print('PASS: exact old-path loss/gradient/RNG, patch isolation, exponential gate, both gradients, one paired forward')

if __name__=='__main__':
    test()
