"""Offline functional checks. No dataset, persistent runs or optimizer updates."""
import argparse, importlib.util, os, pickle, sys, tempfile
from pathlib import Path
import torch

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root/'train/padis-mri'), str(root/'eval')]
from training.networks_opa_nre import OPANRE, ARCH, inner, tiles, Patch_EDMPrecond
from training.patch_overlap_independent_loss import IndependentNoiseOverlapPatch_EDMLoss
from denoise_padding import denoisedFromPatches
from eval_pula.score_opa import PatchScore
from eval_pula.score_batch import TrajectoryPatchScore

def check(a, tmp):
    spec = importlib.util.spec_from_file_location('independent_f4', a.reference)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    torch.manual_seed(123)
    torch.set_num_threads(3)
    dev = a.device
    reference = ref.NoiseResponseEstimator()
    path = a.checkpoint
    if path:
        reference.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'])
    else:
        print('Synthetic F4 weights (nonzero head)')
        torch.nn.init.normal_(reference.head.weight, std=.025)
        path = tmp/'fixture.pt'
        torch.save(dict(architecture=ARCH,config=dict(tail_fraction=.2,width=32,patch=64,sigma_data=.5),
                        model=reference.state_dict()),path)
    reference.eval().requires_grad_(False).to(dev)
    kw = dict(img_resolution=512,img_channels=4,out_channels=2,model_type='SongUNet',
              model_channels=128,channel_mult=[2,2,2],dropout=.05,
              embedding_type='positional',encoder_type='standard',decoder_type='standard',
              channel_mult_noise=1,resample_filter=[1,1])
    if a.small:
        kw.update(model_channels=32,num_blocks=1)
    m = OPANRE(nre_checkpoint=str(path),nre_mode='all',nre_sigma_max=.3,**kw).to(dev)
    m.train().requires_grad_(True)
    assert not m.nre.training and not any(p.requires_grad for p in m.nre.parameters())
    optimizer=torch.optim.Adam(m.model.parameters(),lr=1e-4)
    assert not set(m.nre.parameters()).intersection(optimizer.param_groups[0]['params'])
    del optimizer
    s = torch.tensor([1,.3,.1,.03,.01,.003,3],device=dev)
    z = torch.randn(len(s),2,78,78,device=dev)
    c = m.condition(inner(z),s,z)
    expected = reference.predict_patch_condition(z,s)
    torch.testing.assert_close(c,expected,rtol=0,atol=0)
    m.nre_mode='active'
    gated=m.condition(inner(z),s,z)
    torch.testing.assert_close(gated[1:6],c[1:6],atol=2e-6,rtol=2e-5)
    assert not gated[[0,6]].count_nonzero() and (c.abs().flatten(1).sum(1)>0).all()
    print('F4 max error',float((c-expected).abs().max()),'Active RMS',gated.square().mean((1,2,3)).sqrt().tolist())
    field=torch.randn(1,2,128,128,device=dev)
    context=tiles(field,torch.tensor([[0,0],[10,12],[64,64]],device=dev))
    assert torch.equal(context[1],field[0,:,3:81,5:83])
    assert not context[0,:,:7].count_nonzero() and not context[2,:,-7:].count_nonzero()
    m.nre_mode='all'
    loss=IndependentNoiseOverlapPatch_EDMLoss(lambda_overlap=1.25,alignment_mode='symmetric',
            pair_geometry='identical',spatial_weight_mode='uniform')
    captured={}
    def capture(module,args,kwargs):
        x,sig=args
        if x.shape[-1] == 64:
            h=kwargs['nre_halo']
            assert torch.equal(inner(h),x)
            assert torch.equal(*sig.chunk(2)) and torch.equal(*kwargs['x_pos'].chunk(2))
            assert not torch.equal(*x.chunk(2)) and not torch.equal(*h[:,:,:7].chunk(2))
            captured['response']=reference.predict_patch_condition(h,sig)
    def check_input(module,args):
        cond=args[0][:,4:]
        if cond.shape[-1]!=64:
            assert not cond.count_nonzero()
        else:
            torch.testing.assert_close(cond,captured['response'])
            assert not torch.equal(*cond.chunk(2))
    hooks=[m.register_forward_pre_hook(capture,with_kwargs=True),m.model.register_forward_pre_hook(check_input)]
    for p,n in [(16,64),(32,32),(64,16)]:
        m.zero_grad(set_to_none=True)
        images=torch.randn(n if a.full_batch else 1,2,512,512,device=dev)
        value=loss(m,images,p,512).mean()
        value.backward()
        assert value.isfinite() and all(t.grad is None for t in m.nre.parameters())
        assert all(t.grad is not None and t.grad.isfinite().all() for t in m.model.parameters())
        print('PASS forward/backward',p,len(images),value.item())
    for hook in hooks: hook.remove()
    from torch_utils import training_stats
    training_stats.default_collector.update()
    stats=training_stats.default_collector.as_dict()
    print('NRE stats', {k:v['mean'] for k,v in stats.items() if k.startswith('NRE/')})
    assert stats['NRE/active_fraction']['mean'] < stats['NRE/active_fraction_p64']['mean']
    m.zero_grad(set_to_none=True)
    m.eval().requires_grad_(False)
    m.nre_mode='active'
    def predict(model):
        return model(inner(z[1:2]),s[1:2],torch.zeros_like(inner(z[1:2])),nre_halo=z[1:2])
    before=predict(m)
    with (tmp/'snapshot.pkl').open('wb') as f:
        pickle.dump(dict(ema=m,loss_fn=loss),f)
    if not a.checkpoint: path.unlink()
    del m
    with (tmp/'snapshot.pkl').open('rb') as f:
        m=pickle.load(f)['ema']
    assert m.nre_mode=='active' and m.nre_sigma_max==.3
    torch.testing.assert_close(before,predict(m),atol=0,rtol=0)
    print('PASS snapshot')
    # Probe outside the central crop: no direct image or skip path can reach it.
    field=field.requires_grad_()
    tile=tiles(field,torch.tensor([[24,24]],device=dev))
    out=m(inner(tile),s[2:3],torch.zeros_like(inner(tile)),nre_halo=tile)
    grad=torch.autograd.grad(out.sum(),field)[0]
    assert grad.isfinite().all() and grad[:,:,:24].abs().sum()>0
    print('PASS halo-only gradient',grad[:,:,:24].abs().max().item())
    os.environ['PADIS_PATCH_BATCH']='1'
    os.environ['PADIS_PATCH_CHECKPOINT']='1'
    state=torch.randn(1,1,64,64,device=dev,dtype=torch.complex64,requires_grad=True)
    scorer=PatchScore(m,64,64,64,dev)
    y=scorer.denoise_padded(torch.nn.functional.pad(state,(64,)*4),.1,(3,61))
    g=torch.autograd.grad(y.abs().sum(),state)[0]
    assert g.isfinite().all() and g.abs().sum()>0
    os.environ['PADIS_PATCH_CHECKPOINT']='0'
    batch=TrajectoryPatchScore(m,64,64,64,dev)
    actual=batch.denoise(state,.1,[(3,61)])
    torch.testing.assert_close(actual,scorer.denoise(state,.1,(3,61)))
    print('PASS DPS gradient and pULA trajectory')
    # Standard DPS helper, on a noisy padded field including nonzero padding.
    x=torch.randn(1,2,192,192,device=dev,requires_grad=True)
    y=denoisedFromPatches(m,x,s[2],scorer.positions,None,scorer.indices,t_goal=0)
    dx=torch.autograd.grad(y.square().mean(),x)[0]
    assert dx.isfinite().all() and dx.abs().sum()>0
    print('PASS standard DPS helper')
    if dev.startswith('cuda'): print('Peak allocated GiB',torch.cuda.max_memory_allocated()/2**30)
    for tag,source in [('E0',a.e0),('OPA',a.opa)]:
        if source:
            with open(source,'rb') as f: old=pickle.load(f)['ema'].eval().to(dev)
        else:
            old=pickle.loads(pickle.dumps(Patch_EDMPrecond(**kw))).eval().to(dev)
        with torch.no_grad():
            result=PatchScore(old,64,64,64,dev).denoise(state,.1,(0,0))
            assert result.isfinite().all()
        print(tag,source or 'synthetic legacy four-channel roundtrip', 'PASS')
        del old

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--reference',default=root/'NoiseResponse/train_noise_response.py')
    p.add_argument('--device',default='cpu')
    for arg in ['checkpoint','e0','opa']: p.add_argument('--'+arg)
    for arg in ['small','full-batch']: p.add_argument('--'+arg,action='store_true')
    with tempfile.TemporaryDirectory() as folder:
        check(p.parse_args(),Path(folder))
