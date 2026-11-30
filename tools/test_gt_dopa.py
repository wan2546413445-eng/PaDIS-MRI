"""CPU checks of the actual loss module and 16/32/64 training branches."""
from pathlib import Path
import sys
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'train/padis-mri')]
from training.patch_overlap_gt_directional_loss import GTDirectionalOverlapPatch_EDMLoss as Loss, directional_pixel_loss
from training.patch_overlap_independent_loss import IndependentNoiseOverlapPatch_EDMLoss as Original

class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor([.7,.9]).reshape(1,2,1,1))
    def forward(self,x,sigma,**kwargs):
        self.prediction = x*self.scale
        self.sigma = sigma
        self.noisy = x.detach().clone()
        return self.prediction

def evaluate(cls, size, lam, mode, images):
    net=Probe()
    fn=cls(lambda_overlap=lam,alignment_mode='symmetric',pair_geometry='identical',spatial_weight_mode='uniform',consistency_weight=mode)
    torch.manual_seed(123)
    loss=fn(net,images,size,images.shape[-1])
    grad,=torch.autograd.grad(loss.sum(),net.scale)
    return loss.detach(), grad, net.noisy

def main():
    # three pixels: teacher1, teacher2, tie. Real+imag use the same teacher.
    a=torch.tensor([.9,1.4,.8,1.0,1.0,1.0]).reshape(1,2,1,3).requires_grad_()
    b=torch.tensor([1.3,1.1,1.2,1.1,1.0,1.0]).reshape_as(a).requires_grad_()
    g=torch.ones_like(a)
    # Set exact tie (binary-representable values).
    with torch.no_grad(): a[0,0,0,2]=.75; b[0,0,0,2]=1.25
    aux,choose=directional_pixel_loss(a,b,g)
    torch.testing.assert_close(choose.flatten(),torch.tensor([1.,0.,.5]))
    assert not choose.requires_grad
    torch.testing.assert_close(aux,2*(a-b).square())
    ga,gb=torch.autograd.grad(aux.sum(),(a,b))
    torch.testing.assert_close(ga,4*(1-choose)*(a-b))
    torch.testing.assert_close(gb,4*choose*(b-a))
    other,swapped=directional_pixel_loss(b,a,g)
    torch.testing.assert_close(other,aux);torch.testing.assert_close(swapped,1-choose)
    images=torch.full((3,2,96,96),.2)
    for size in (16,32,64):
        for lam in (0.,1.25):
            ref=evaluate(Original,size,lam,'uniform',images)
            for mode in (['uniform','gt_directional'] if size!=64 or lam==0 else ['uniform']):
                for x,y in zip(evaluate(Loss,size,lam,mode,images),ref):
                    torch.testing.assert_close(x,y,atol=0,rtol=0)
    net=Probe();fn=Loss(lambda_overlap=1.25,alignment_mode='symmetric',pair_geometry='identical',spatial_weight_mode='uniform',consistency_weight='gt_directional')
    torch.manual_seed(123); actual=fn(net,images,64,96)
    d1,d2=net.prediction.chunk(2); sigma=net.sigma.chunk(2)[0]
    w=(sigma.square()+.25)/(.5*sigma).square()
    e1=(d1-.2).square().mean(1,keepdim=True); e2=(d2-.2).square().mean(1,keepdim=True)
    choose=((e1<e2).float()+.5*(e1==e2).float()).detach()
    directed=2*(choose*(d2-d1.detach()).square()+(1-choose)*(d1-d2.detach()).square())
    expected=w*((d1-.2).square()+(d2-.2).square())/2+1.25*(w*directed).mean((1,2,3),keepdim=True)
    torch.testing.assert_close(actual,expected)
    ga,=torch.autograd.grad(actual.sum(),net.prediction,retain_graph=True)
    gb,=torch.autograd.grad(expected.sum(),net.prediction)
    torch.testing.assert_close(ga,gb)
    print('PASS: exact gradient routing, tie, view symmetry, 16/32 fallback, lambda=0, uniform and 64px objective')
if __name__=='__main__': main()
