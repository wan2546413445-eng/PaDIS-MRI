"""CPU synthetic tests only. Run via bash/run_codip_ca_ndgr.sh test."""
import copy
import io
from contextlib import nullcontext
import torch
from training.networks import Patch_EDMPrecond, LocalStructureConv
from training.patch_overlap_independent_loss import IndependentNoiseOverlapPatch_EDMLoss
from training.ca_ndgr import Router, GroupConv, groups, project
from tools.fuse_lsc import fuse

torch.set_num_threads(1)
torch.manual_seed(123)
close = torch.testing.assert_close


def geometry():
    cases = [([1,0],[0,1],[-1,-2]), ([1,0],[1,0],[-2,3]),
             ([1,0],[-1,0],[-2,3]), ([1,0],[-1,1e-8],[-2,-3]),
             ([1,0],[1,1e-9],[-2,3]), ([0,0],[1,0],[-3,1]),
             ([1,0],[0,1],[1,2]), ([1,0],[0,1],[0,0])]
    cases += torch.randn(100,3,2,dtype=torch.float64).tolist()
    for triple in cases:
        a,b,d = torch.tensor(triple,dtype=torch.float64)
        y,changed = project(d,a,b)
        if min(a.norm(),b.norm()) == 0:
            close(y,d)
            continue
        # Independent 2D reference: enumerate both oriented rays of each line.
        choices = [torch.zeros_like(d), d]
        for n in [a,b]:
            t = torch.stack((-n[1],n[0])) / n.norm()
            for ray in [t,-t]:
                choices.append(ray * ray.dot(d).clamp_min(0))
        valid = [z for z in choices if min(z@a,z@b) >= -1e-12]
        ref = min(valid,key=lambda z:(z-d).norm())
        close(y,ref,atol=1e-10,rtol=1e-10)
        assert min(y@a,y@b) >= -1e-10
    for s in (torch.tensor([.1,.8,.8,.1]),torch.tensor([float('nan')]*4)):
        try:
            groups(s,64,4)
        except ValueError:
            continue
        raise AssertionError('Invalid sigma accepted')
    print('PASS geometry, collinear, empty, invalid sigma')


def grouped():
    m = LocalStructureConv(2,3,3,balanced_lsc=True).double()
    ref = copy.deepcopy(m)
    coeff = list(m.coefficients.values())
    cache = [torch.zeros_like(p) for p in coeff]
    expected = torch.zeros(2,*cache[0].shape,dtype=torch.double)
    for side,values in [(16,[.5,.7,.2]),(32,[.1,.3]),(64,[.6,.2,.5]),(16,[.6,.9])]:
        n = len(values)
        s = torch.tensor(values * (2 if side == 64 else 1))
        x = torch.randn(len(s),2,side,side,dtype=torch.double,requires_grad=True)
        xr = x.detach().clone().requires_grad_()
        y = GroupConv.apply(x,m.effective_weight(),groups(s,side,len(s)),cache)
        y = y + m.bias[None,:,None,None]
        z = ref(xr)
        close(y,z)
        def loss(t):
            if side == 64:
                a,b = t.chunk(2)
                t = .5*(a.square()+b.square()) + 1.25*(a-b).square()
            else:
                t = t.square()
            return t.flatten(1).sum(1)/(4*n)
        terms = loss(z)
        for i,v in enumerate(values):
            gs = torch.autograd.grad(terms[i],list(ref.coefficients.values()),retain_graph=True)
            if v <= .5:
                expected.add_(torch.stack(gs))
        terms.sum().backward()
        loss(y).sum().backward()
        close(x.grad,xr.grad,atol=1e-10,rtol=1e-10)
        for p,q in zip(m.parameters(),ref.parameters()):
            close(p.grad,q.grad,atol=1e-9,rtol=1e-10)
        for p,q,l,e in zip(coeff,ref.coefficients.values(),cache,expected):
            close(l,e,atol=1e-9,rtol=1e-10)
            close(p.grad-l,q.grad-e,atol=1e-9,rtol=1e-10)
    print('PASS FP64 four rounds, threshold, empty groups, paired coupling, all gradients')


def model():
    return Patch_EDMPrecond(img_resolution=128,img_channels=4,out_channels=2,
        model_type='SongUNet',model_channels=8,channel_mult=[2,2,2],
        lsc_branches=3,balanced_lsc=True,lsc_scale_shift=True,dropout=.05)


def integration():
    loss = IndependentNoiseOverlapPatch_EDMLoss(lambda_overlap=1.25,alignment_mode='symmetric',
        pair_geometry='identical',spatial_weight_mode='uniform')
    net = model()
    other = copy.deepcopy(net)
    def make(m):
        return (m,torch.optim.Adam(m.parameters(),lr=1e-4),copy.deepcopy(m).requires_grad_(False))
    a,b = make(net),make(other)

    # Make the first-step optimizer direction oppose L on one FDC only.
    probe = copy.deepcopy(net)
    route = Router(probe)
    route.count, route.rounds = [1,1],4
    for _,p,acc in route.targets:
        p.grad = torch.ones_like(p)
        acc.fill_(.5)
    route.targets[0][2].fill_(-1)
    opt = torch.optim.Adam(probe.parameters(),lr=1e-4)
    stats = route.step(opt)
    target = route.targets[0][1]
    close(target,torch.zeros_like(target),atol=1e-10,rtol=0)
    close(opt.state[target]['exp_avg'],torch.full_like(target,.1))
    close(opt.state[target]['exp_avg_sq'],torch.full_like(target,.001))
    assert stats['fdc'][0].item() == 1/27 and stats['sdc'][0] == 0
    assert opt.state[target]['step'] == 1
    print('PASS forced conflict, branch isolation and untouched Adam state')

    def iteration(state,mode,seed):
        m,opt,ema = state
        opt.zero_grad(set_to_none=True)
        route = Router(m) if mode else None
        torch.manual_seed(seed)
        outputs = []
        for side in [16,32,64,16]:
            images = torch.randn(2,2,128,128)
            with route.capture() if route else nullcontext():
                value = loss(m,images,side,128)
            outputs.append(value.detach())
            (value.sum()/8).backward()
        if mode == 2:
            stats = route.step(opt)
            print('routing',route.count,stats)
        else:
            opt.step()
        with torch.no_grad():
            for p,q in zip(m.parameters(),ema.parameters()):
                old = q.clone()
                q.copy_(p.lerp(q,.8))
                close(q,p*.2+old*.8,atol=2e-7,rtol=2e-6)
        return outputs

    def compare(a,b,exact=False):
        tol = dict(atol=0,rtol=0) if exact else dict(atol=2e-6,rtol=2e-4)
        for p,q in zip(a[0].parameters(),b[0].parameters()):
            close(p.grad,q.grad,**tol)
            close(p,q,**tol)
            for k in ('step','exp_avg','exp_avg_sq'):
                close(a[1].state[p][k],b[1].state[q][k],**tol)
        close(a[2].state_dict(),b[2].state_dict(),**tol)
    close(iteration(a,0,22),iteration(b,1,22),atol=0,rtol=0)
    compare(a,b)
    print('PASS static vs grouped bypass, real OPA, Adam moments and EMA')
    b = make(model())
    b[0].load_state_dict(a[0].state_dict(),strict=True)
    iteration(b,2,23)
    stream = io.BytesIO()
    torch.save((b[0].state_dict(),b[1].state_dict(),b[2].state_dict()),stream)
    stream.seek(0)
    c = make(model())
    for obj,payload in zip(c,torch.load(stream,weights_only=True)):
        obj.load_state_dict(payload)
    iteration(b,2,24)
    iteration(c,2,24)
    compare(b,c,True)
    print('PASS active correction, EMA, static loading, continuous vs resumed step')
    ema = b[2].eval()
    plain = fuse(ema)
    assert not any(hasattr(m,'coefficients') or hasattr(m,'ms_out') or
                   isinstance(m,Router) or 'forward' in vars(m) for m in plain.modules())
    assert set(plain.state_dict()) == {k for k in ema.state_dict() if '.coefficients.' not in k}
    for side in (16,32,64):
        x = torch.randn(1,2,side,side,requires_grad=True)
        pos,probe = torch.randn_like(x),torch.randn_like(x)
        def vjp(m):
            y = m(x,torch.tensor([.1]),x_pos=pos)
            return y,torch.autograd.grad(y,x,probe)[0]
        close(vjp(ema),vjp(plain),atol=1e-6,rtol=1e-5)
    print('PASS 27-layer deployment outputs and input VJPs')


if __name__ == '__main__':
    geometry()
    grouped()
    integration()
