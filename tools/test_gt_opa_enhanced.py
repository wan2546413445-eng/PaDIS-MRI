"""Check actual loss and gradient against previous GT-OPA and uniform OPA."""
from pathlib import Path
import sys
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'train/padis-mri')]
from training.patch_overlap_gt_enhanced_loss import GTEnhancedOverlapPatch_EDMLoss as Enhanced, gt_weight
from training.patch_overlap_independent_loss import IndependentNoiseOverlapPatch_EDMLoss as Original

class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor([.7,.9]).reshape(1,2,1,1))
    def forward(self,x,sigma,**kwargs):
        self.prediction=x*self.scale
        self.sigma=sigma
        return self.prediction

def evaluate(cls, images, size, lam, mode):
    net=Probe()
    fn=cls(lambda_overlap=lam, alignment_mode='symmetric', pair_geometry='identical', spatial_weight_mode='uniform', consistency_weight=mode)
    torch.manual_seed(123)
    loss=fn(net,images,size,images.shape[-1])
    grad,=torch.autograd.grad(loss.mean(),net.scale)
    return loss.detach(),grad.detach()

def main():
    a=torch.tensor([.16,.18,.20,.24,.20]).reshape(1,1,1,5).requires_grad_()
    b=torch.tensor([.24,.26,.28,.32,.20]).reshape_as(a).requires_grad_()
    gt=torch.full_like(a,.2)
    q=gt_weight(a,b,gt); c=1+q
    torch.testing.assert_close(c.flatten(),torch.tensor([2.,1.8,1.5,1.2,1.]))
    assert not c.requires_grad
    g1,g2=torch.autograd.grad((c*(a-b).square()).sum(),(a,b))
    torch.testing.assert_close(g1,2*c*(a-b));torch.testing.assert_close(g2,-g1)
    images=torch.full((3,2,96,96),.2)
    lam=1.25
    for size in (16,32,64):
        for v in (0.,lam):
            new=evaluate(Enhanced,images,size,v,'gt_enhanced')
            uniform=evaluate(Original,images,size,v,'uniform')
            if size!=64 or v==0:
                for x,y in zip(new,uniform): torch.testing.assert_close(x,y,rtol=0,atol=0)
            else:
                weighted=evaluate(Original,images,size,v,'gt_aware')
                edm=evaluate(Original,images,size,0.,'uniform')
                # Enhanced = uniform + old GT-OPA - EDM, both loss and parameter gradient.
                for x,u,g,e in zip(new,uniform,weighted,edm): torch.testing.assert_close(x,u+g-e,rtol=2e-5,atol=2e-6)
    print('PASS: enhanced weights, detached two-way gradients, all scales, exact inactive/zero-lambda regressions, loss/gradient composition')
if __name__=='__main__': main()
