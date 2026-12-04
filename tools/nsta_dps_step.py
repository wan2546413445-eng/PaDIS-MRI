"""One real DPS update on sample 26 using the existing evaluator/sampler.
The test temporarily truncates the requested 47-level schedule to its first interval;
no posterior implementation or training configuration is modified on disk.
"""
import argparse, gc, os, pickle, statistics, time
from unittest.mock import patch
import torch
import recon
from evaluator_fixed_seed123 import DPSHyperEvaluator

def run(snapshot,args):
    with open(snapshot,'rb') as f: net=pickle.load(f)['ema'].eval().requires_grad_(False).cuda()
    expected=int(os.environ.get('PADIS_PATCH_BATCH','49')); observed=[]
    if not 1<=expected<=49: raise ValueError('PADIS_PATCH_BATCH must be 1..49')
    def record(m,i,kw): observed.append((i[0] if i else kw['x']).shape[0])
    hook=net.register_forward_pre_hook(record,with_kwargs=True)
    evaluator=DPSHyperEvaluator(model=net,mask_select=args.mask,val_dir=args.val_dir,image_size=384,pad=64,psize=64,seed=123,sample_indices=[26])
    measurement,clean,operator=evaluator._load_sample(26)
    original_schedule=recon._ve_base_schedule; original_grad=torch.autograd.grad
    gradients=[]
    def first_interval(net,num_sigmas,sigma_min,sigma_max,rho,device):
        return original_schedule(net,47,.01,1.,7.,device)[:2]
    def capture(*a,**kw):
        result=original_grad(*a,**kw); gradients.append(result[0].detach().cpu());return result
    times=[]; peaks=[]
    try:
        with patch.object(recon,'_ve_base_schedule',first_interval):
            for i in range(4):
                evaluator._set_sample_seed(idx=26,gpu_id=0); evaluator._reset_sample_latent(gpu_id=0)
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
                with patch.object(torch.autograd,'grad',capture if i==3 else original_grad):
                    out=evaluator.dps2_wrapper(inverse_op=operator,measurement=measurement,clean=clean,zeta=3.,pad=64,psize=64,num_steps=47,inner_loops=1)[0]
                torch.cuda.synchronize(); seconds=time.perf_counter()-start
                if i in (1,2):
                    times.append(seconds);peaks.append((torch.cuda.max_memory_allocated()/2**30,torch.cuda.max_memory_reserved()/2**30))
        assert len(gradients)==1, f'Expected one real likelihood gradient, got {len(gradients)}'
        assert torch.isfinite(gradients[0]).all() and torch.isfinite(torch.as_tensor(out)).all()
        if max(observed,default=0)!=expected:raise RuntimeError(f'Actual patch batch {max(observed,default=0)} != requested {expected}')
        print(snapshot,'real first DPS update median_s',statistics.median(times),'peak allocated/reserved GiB',max(p[0] for p in peaks),max(p[1] for p in peaks),'actual patch batch',max(observed),'likelihood gradient finite',True,'gradient max abs',gradients[0].abs().max().item(),flush=True)
    finally: hook.remove()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('snapshots',nargs='+');p.add_argument('--mask',type=int,choices=[4,7],default=7);p.add_argument('--val-dir',default=os.getenv('VAL_DIR','/mnt/SSD2/wsy/brain_multicoil/fastmri_3T_eval/val_t1-flair_subsamp/32dB'));a=p.parse_args()
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    for s in a.snapshots:
        run(s,a);gc.collect();torch.cuda.empty_cache()
