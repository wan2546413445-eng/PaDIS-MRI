"""Mathematical and full-model checks, including fused input gradients.
Standalone math uses the exact module AST only if --math-only is set.
Full-model checks require the project's real torch_utils.persistence.
"""
import argparse, ast, pathlib, time, gc
import torch

def standalone():
    path=pathlib.Path(__file__).resolve().parents[1]/'train/padis-mri/training/networks_nsta.py'
    tree=ast.parse(path.read_text()); node=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='NoiseConditionedStructureTensorAttention'); node.decorator_list=[]
    ns={'torch':torch}; exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns); return ns[node.name]

def math_checks(cls):
    torch.manual_seed(123); mod=cls(256,512); assert sum(p.numel() for p in mod.parameters())==28720
    r,c=torch.meshgrid(torch.arange(16,dtype=torch.float64),torch.arange(16,dtype=torch.float64),indexing='ij')
    patterns={'constant+':torch.ones_like(r),'constant-':-torch.ones_like(r),'zero':torch.zeros_like(r),'horizontal':(r>=8).double(),'vertical':(c>=8).double(),'diagonal':(r+c>=15).double(),'dark_h':-(r==8).double(),'dark_v':-(c==8).double(),'weak':-1e-3*(r==8).double(),'stripe':(-1.)**c,'checker':(-1.)**(r+c),'noise':torch.randn_like(r),'tiny':1e-5*torch.randn_like(r),'high':1e3*torch.randn_like(r)}
    for name,v in patterns.items():
        z=v[None,None].requires_grad_(); xx,yy,xy,e,d=mod.tensor_components(z)
        assert torch.isfinite(d).all() and d.min()>=0 and d.max()<=1+1e-12
        assert (xx*yy-xy.square()).min()>=-1e-12*max(1.,e.max().item()**2)
        ee,dd=mod.structure_tensor(-z); torch.testing.assert_close(ee,e); torch.testing.assert_close(dd,d)
        ee,dd=mod.structure_tensor(z.transpose(-1,-2)); torch.testing.assert_close(ee,e.transpose(-1,-2)); torch.testing.assert_close(dd,d.transpose(-1,-2))
        if name in ('constant+','constant-','zero'): assert not e.any() and not d.any()
        if name in ('stripe','checker'): assert e.min()>0
        grad=torch.autograd.grad((torch.log1p(e)+d).mean(),z)[0]; assert grad.isfinite().all()
        print(name,'E mean',e.mean().item(),'D mean',d.mean().item(),'max grad',grad.abs().max().item(),flush=True)
    z=(torch.randn(1,1,4,4,dtype=torch.float64)*1e-3).requires_grad_(); assert torch.autograd.gradcheck(mod.structure_tensor,(z,),eps=1e-7,atol=1e-5,rtol=1e-3)
    x=torch.randn(2,256,16,16,requires_grad=True); emb=torch.randn(2,512,requires_grad=True); y=mod(x,emb); y.square().mean().backward()
    for name,p in [('x',x),('embedding',emb),*mod.named_parameters()]: assert p.grad is not None and p.grad.isfinite().all() and p.grad.any(),name
    assert not torch.equal(mod.describe(x,emb)['attention'],mod.describe(x,emb+1)['attention'])
    assert (2*torch.sigmoid(torch.zeros(1))).item()==1
    for amp in (0.,1e-5,1e-4,1e-3,1e-2,1.,1e3):
        xx=(torch.ones(1,256,8,8)+amp*torch.randn(1,256,8,8)).requires_grad_()
        y=mod(xx,emb[:1]); g=torch.autograd.grad(y.mean(),xx)[0]
        assert g.isfinite().all(); print('near-constant/full module amp',amp,'max input grad',g.abs().max().item())
    print('Math, FP64 gradcheck, parameter and embedding gradients PASS',flush=True)

def build(enabled):
    from training.networks_nsta import Patch_EDMPrecond
    torch.manual_seed(123)
    return Patch_EDMPrecond(model_type='SongUNet',img_resolution=512,img_channels=4,out_channels=2,model_channels=128,channel_mult=[2,2,2],num_blocks=4,dropout=.05,lsc_branches=3,balanced_lsc=True,lsc_scale_shift=True,nsta=enabled).eval()

def inputs(side,b,device):
    torch.manual_seed(1234); x=torch.randn(b,2,side,side,device=device); return x,torch.randn_like(x),torch.full((b,),.1,device=device)

def full(device,batch,bench):
    from fuse_nsta import fuse
    net=build(True); base=build(False)
    assert net.model.nsta_block=='512x512_block3'; assert sum(hasattr(m,'coefficients') for m in net.modules())==27
    for k,v in base.state_dict().items(): torch.testing.assert_close(net.state_dict()[k],v,rtol=0,atol=0)
    print('Identical initial backbone; NSTA params',sum(p.numel() for p in net.model.nsta.parameters()),flush=True)
    # Capture all encoder outputs without retaining autograd graphs.
    def run(model,x,pos,s):
        values={}; calls=[]
        hs=[m.register_forward_hook(lambda m,i,o,k=k:values.__setitem__(k,o.detach().cpu())) for k,m in model.model.enc.items()]
        selected=[]; consumed=[]
        if hasattr(model.model,'nsta'):
            def capture(m,i,o):
                calls.append((tuple(i[0].shape),float((o-i[0]).abs().max())))
                selected.append(o.detach().cpu())
            hs.append(model.model.nsta.register_forward_hook(capture))
            decoder=model.model.dec['512x512_block0']
            hs.append(decoder.register_forward_pre_hook(lambda m,i:consumed.append(i[0][:,-256:].detach().cpu())))
        with torch.no_grad(): model(x,s,x_pos=pos)
        if selected:
            assert len(consumed)==1
            torch.testing.assert_close(consumed[0],selected[0],rtol=0,atol=0)
        for h in hs:h.remove()
        return values,calls
    for side in (16,32,64):
        x,pos,s=inputs(side,1,'cpu'); v,c=run(net,x,pos,s); w,_=run(base,x,pos,s)
        for k in w: torch.testing.assert_close(v[k],w[k],rtol=0,atol=0)
        assert len(c)==1 and c[0][0]==(1,256,side,side) and c[0][1]>0
        print('Encoder isolation and one NSTA call',side,c,flush=True)
    del base; gc.collect()
    net.to(device)
    for side in (16,32,64):
        x,pos,s=inputs(side,batch,device); x.requires_grad_(); net.zero_grad(set_to_none=True); y=net(x,s,x_pos=pos); y.square().mean().backward()
        assert x.grad.isfinite().all() and all(p.grad is not None and p.grad.isfinite().all() for p in net.model.nsta.parameters()); print('Full EDM forward/backward',side,batch,tuple(y.shape),flush=True)
    net.zero_grad(set_to_none=True)
    # Nonzero difference coefficients exercise actual fusion, not just zero-initialized kernels.
    with torch.no_grad():
        for m in net.modules():
            if hasattr(m,'coefficients'):
                for p in m.coefficients.values(): p.normal_(std=.002)
    net.requires_grad_(False); fused=fuse(net)
    for side in (16,32,64):
        x,pos,s=inputs(side,1,device); x.requires_grad_(); y=net(x,s,x_pos=pos); g=torch.autograd.grad(y.square().mean(),x)[0]; yy=fused(x,s,x_pos=pos); gg=torch.autograd.grad(yy.square().mean(),x)[0]
        torch.testing.assert_close(yy,y,rtol=1e-4,atol=2e-6); torch.testing.assert_close(gg,g,rtol=1e-4,atol=2e-6)
        print('Fusion output/gradient',side,(yy-y).abs().max().item(),(gg-g).abs().max().item(),flush=True)
    print('Train / deployed parameter counts',sum(p.numel() for p in net.parameters()),sum(p.numel() for p in fused.parameters()),flush=True)
    del net, fused, x, pos, s, y, yy, g, gg; gc.collect()
    if bench:
        if device!='cuda': raise RuntimeError('CUDA needed')
        for enabled in (False,True):
            # Build and fuse on CPU, keep only one deployment model on GPU.
            model=fuse(build(enabled).cpu()).to(device)
            x,pos,s=inputs(64,bench,device); x.requires_grad_()
            # Identical warm-up, no retained graph before resetting memory stats.
            y=model(x,s,x_pos=pos); g=torch.autograd.grad(y.square().mean(),x)[0]; del y,g
            torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t=time.perf_counter()
            y=model(x,s,x_pos=pos); torch.cuda.synchronize(); mid=time.perf_counter(); g=torch.autograd.grad(y.square().mean(),x)[0]; torch.cuda.synchronize(); assert g.isfinite().all()
            print('Denoiser-only CUDA',enabled,bench,'forward s',mid-t,'fwd+bwd s',time.perf_counter()-t,'allocated GiB',torch.cuda.max_memory_allocated()/2**30,'reserved GiB',torch.cuda.max_memory_reserved()/2**30,flush=True)
            del model,x,pos,s,y,g; torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--math-only',action='store_true'); p.add_argument('--device',default='cpu'); p.add_argument('--batch',type=int,default=4); p.add_argument('--bench',type=int,default=0); a=p.parse_args(); torch.set_num_threads(4)
    math_checks(standalone())
    if not a.math_only: full(a.device,a.batch,a.bench)
