"""Use the project's existing fixed-seed DPS evaluator; override only the requested schedule.
No on-disk posterior modification. Records real reconstruction memory/time and verifies patch batch.
"""
import argparse, functools, inspect, json, os, sys, time
from pathlib import Path
import torch

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True,type=Path); p.add_argument('--val-dir',required=True,type=Path); p.add_argument('--out',required=True,type=Path); p.add_argument('--mask',type=int,choices=[4,7],default=7); p.add_argument('--samples',default='26'); p.add_argument('--diagnostic-patch',type=int,default=None); a=p.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required for real DPS profiling')
    root=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(root/'eval')); sys.path.insert(0,str(root)); sys.path.insert(0,str(root/'train/padis-mri'))
    import evaluator_fixed_seed123 as evaluator
    import importlib.util
    spec=importlib.util.spec_from_file_location('padis_original_eval_runner',root/'eval/run.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    original=evaluator.dps2; sig=inspect.signature(original)
    required={'net','sigma_min','sigma_max','rho','num_steps','inner_loops','psize','pad','zeta'}
    if not required.issubset(sig.parameters): raise RuntimeError(f'Local dps2 signature differs: {sig}')
    expected_batch=int(os.environ.get('PADIS_PATCH_BATCH','49'))
    if not 1<=expected_batch<=49: raise ValueError('PADIS_PATCH_BATCH must be 1..49')
    a.out.mkdir(parents=True,exist_ok=False); records=[]
    @functools.wraps(original)
    def checked_dps(*args,**kwargs):
        bound=sig.bind(*args,**kwargs); bound.apply_defaults()
        bound.arguments.update(sigma_min=.003,sigma_max=1.,rho=7.)
        for key,expected in [('num_steps',47),('inner_loops',5),('psize',64),('pad',64),('zeta',3.)]:
            if bound.arguments[key]!=expected: raise RuntimeError(f'Unexpected DPS {key}={bound.arguments[key]}')
        model=bound.arguments['net']; calls=[]; grad_checks=[]; hooks=[]; timing=[]; diag_seen=set(); latest={}
        target_sigmas=(1.,.5,.1,.03,.01,.003)
        # Determine the closest actual nominal schedule level for each diagnostic target.
        t = (1. ** (1 / 7) + torch.arange(47, dtype=torch.float64)
             / 46 * (.003 ** (1 / 7) - 1. ** (1 / 7))) ** 7
        nearest={float(t[(t-v).abs().argmin()]):v for v in target_sigmas}
        def before(m,inputs,kw):
            x=inputs[0] if inputs else kw['x']; sigma=inputs[1] if len(inputs)>1 else kw['sigma']; calls.append(int(x.shape[0]))
            if not grad_checks and x.requires_grad:
                def verify(g):
                    if not grad_checks: grad_checks.append(bool(torch.isfinite(g).all()))
                x.register_hook(verify)
            if not timing:
                ev1=torch.cuda.Event(enable_timing=True); ev2=torch.cuda.Event(enable_timing=True); ev1.record(); timing.append((ev1,ev2))
            if a.diagnostic_patch is not None:
                val=float(sigma.reshape(-1)[0]); level=min(nearest,key=lambda q:abs(q-val))
                latest.clear()
                if abs(val-level)<1e-5 and level not in diag_seen:
                    idx=a.diagnostic_patch
                    if not 0<=idx<x.shape[0]: raise IndexError(f'Diagnostic patch index {idx} not in batch {x.shape[0]}')
                    pos=kw.get('x_pos',inputs[2] if len(inputs)>2 else None)
                    latest.update(level=level,sigma=val,idx=idx,x=x[idx:idx+1].detach().cpu(),pos=None if pos is None else pos[idx:idx+1].detach().cpu())
        def after(m,inputs,output):
            if len(calls)==1: timing[0][1].record()
        hooks.extend([model.register_forward_pre_hook(before,with_kwargs=True),model.register_forward_hook(after)])
        if a.diagnostic_patch is not None:
            module=model.model.nsta
            def capture(m,inputs,out):
                if not latest:return
                f,emb=inputs; i=latest['idx']; e=emb if emb.shape[0]==1 else emb[i:i+1]
                with torch.no_grad(): d=m.describe(f[i:i+1],e)
                dest=a.out/f"diagnostic_sample{len(records):02d}_sigma{latest['sigma']:.6f}.pt"
                torch.save(dict(**{k:v.detach().cpu() for k,v in d.items()},sigma=latest['sigma'],target_sigma=nearest[latest['level']],noisy_patch=latest['x'],x_pos=latest['pos']),dest)
                diag_seen.add(latest['level']); latest.clear()
            hooks.append(module.register_forward_hook(capture))
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
        print(f"Verified DPS: {bound.arguments['num_steps']} levels, sigma {bound.arguments['sigma_max']} -> {bound.arguments['sigma_min']}; rho={bound.arguments['rho']}; {bound.arguments['inner_loops']} inner loops; PADIS_PATCH_BATCH requested {expected_batch}",flush=True)
        try:
            result=original(*bound.args,**bound.kwargs)
            torch.cuda.synchronize(); seconds=time.perf_counter()-start
            row=dict(sigma_min=bound.arguments['sigma_min'],sigma_max=bound.arguments['sigma_max'],rho=bound.arguments['rho'],seconds=seconds,mean_seconds_per_nominal_update=seconds/235,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,denoiser_calls=len(calls),max_observed_patch_batch=max(calls,default=0),first_patch_input_gradient_finite=grad_checks[0] if grad_checks else None,first_denoiser_forward_ms=timing[0][0].elapsed_time(timing[0][1]) if timing else None,diagnostic=a.diagnostic_patch is not None)
            records.append(row); (a.out/'dps_profile.json').write_text(json.dumps(records,indent=2)); print(row,flush=True)
            if not calls or max(calls)!=expected_batch: raise RuntimeError(f'Actual patch batch {max(calls,default=0)} != requested {expected_batch}; verify local patch splitter supports PADIS_PATCH_BATCH')
            if grad_checks!=[True]: raise RuntimeError(f'No finite patch-input gradient observed: {grad_checks}')
            if not torch.isfinite(torch.as_tensor(result[0])).all(): raise FloatingPointError('Nonfinite reconstructed output')
            return result
        finally:
            for h in hooks: h.remove()
    evaluator.dps2=checked_dps
    # Call the original runner and existing metric code, not a replacement sampler.
    sys.argv=[str(root/'eval/run.py'),'--run_evaluate','--algo','padis','--model_path',str(a.model.resolve()),'--val_dir',str(a.val_dir.resolve()),'--image_size','384','--pad','64','--psize','64','--mask_select',str(a.mask),'--val_count',str(len(a.samples.split(','))),'--sample_indices',a.samples,'--seed','123','--fixed_seed_per_sample','--zeta','3','--steps','47','--inner_loops','5','--report_every','1','--save_dir',str(a.out.resolve()),'--gpus','0']
    runner.main()
    if not records: raise RuntimeError('DPS adapter was not invoked; check the current evaluator integration')
if __name__=='__main__': main()
