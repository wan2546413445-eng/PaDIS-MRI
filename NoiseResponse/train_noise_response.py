#!/usr/bin/env python3
"""Standalone noise-conditioned differential response estimator for PaDIS-MRI.
No changes to PaDIS, EDM, OPA, or DPS. Train on x_est_gt, evaluate on sample_*.pt.
The network observes only z and sigma; GT and injected noise are supervision only.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TRAIN = '/mnt/SSD/wsy/data/fastmri_train_batch0_pilot/brain_train_d384_s200/32dB/noisy.pt'
VAL = '/mnt/SSD2/wsy/brain_multicoil/fastmri_3T_eval/val_t1-flair_subsamp/32dB'
OUT = '/mnt/SSD2/wsy/PaDIS-MRI/PaDIS-MRI-runs/NoiseResponse/NRE_C32_P64_F4_EDM'
DIRECTIONS = [(0,1),(1,0)]
NAMES = ['F_x','F_y']
CHANNEL_NAMES = ['Re_F_x','Re_F_y','Im_F_x','Im_F_y']
RESPONSE_GROUPS = [('all',[0,1,2,3]),('x',[0,2]),('y',[1,3])]
ARCH = 'NRE_F4_central_xy_v1'
HALO = 7  # H radius=1, six 3x3 learned convolutions radius=6.


def load_pt(path, mmap=False):
    # Only load trusted, locally generated PyTorch datasets/checkpoints.
    try:
        return torch.load(path, map_location='cpu', weights_only=False, mmap=mmap)
    except (TypeError, RuntimeError):
        return torch.load(path, map_location='cpu', weights_only=False)


def as_complex_images(x, name):
    if not isinstance(x, torch.Tensor) or not x.is_complex():
        raise ValueError(f'{name}: expected complex tensor, got {type(x)}')
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3:
        raise ValueError(f'{name}: expected [N,H,W], got {tuple(x.shape)}')
    return x


def channels(x):
    return torch.view_as_real(x.to(torch.complex64)).movedim(-1,-3).contiguous()


def crop_with_halo(img, top, left, patch, halo=HALO):
    """Coordinates refer to unpadded image; only clean reference gets zero padding.
    Independent AWGN is added AFTER cropping/padding, including halo pixels.
    """
    h,w = img.shape[-2:]
    t,l = top-halo,left-halo
    b,r = top+patch+halo,left+patch+halo
    result = torch.zeros((b-t,r-l),dtype=img.dtype)
    t0,l0,b0,r0 = max(0,t),max(0,l),min(h,b),min(w,r)
    if b0>t0 and r0>l0:
        result[t0-t:b0-t,l0-l:r0-l] = img[t0:b0,l0:r0]
    return channels(result)


def inner(x, halo=HALO):
    return x[...,halo:-halo,halo:-halo] if halo else x


class NoiseResponseEstimator(nn.Module):
    """Fully convolutional: output 4 signed normalized noise responses.
    Channel order: real x, real y, imaginary x, imaginary y.
    Calling predict_response(z,sigma) returns actual-scale H(n) estimate.
    """
    def __init__(self, width=32, sigma_data=.5):
        super().__init__()
        self.width = width
        self.sigma_data = sigma_data
        kernels=[]
        # Fixed signed central first differences (cross-correlation).
        # No second-order or diagonal kernels. Each kernel norm is sqrt(2).
        for dy,dx in DIRECTIONS:
            k=torch.zeros(3,3)
            k[1+dy,1+dx]=1
            k[1-dy,1-dx]=-1
            kernels.append(k)
        k=torch.stack(kernels)[:,None].repeat(2,1,1,1)
        self.register_buffer('kernels',k)
        self.register_buffer('norms',k.square().sum((1,2,3)).sqrt().view(1,4,1,1))
        self.stem=nn.Conv2d(7,width,3,padding=1)
        self.blocks=nn.ModuleList([nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,width,3,padding=1)) for _ in range(2)])
        self.head=nn.Conv2d(width,4,3,padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def response(self,x):
        return F.conv2d(x,self.kernels,padding=1,groups=2)

    def forward(self,z,sigma):
        sigma=sigma.reshape(-1,1,1,1).to(z)
        ci=(sigma.square()+self.sigma_data**2).rsqrt()
        r=self.response(z)/self.norms
        s=(sigma.log()/4).expand(-1,1,*z.shape[-2:])
        h=F.silu(self.stem(torch.cat((ci*z,ci*r,s),dim=1)))
        for block in self.blocks:
            h=h+block(h)
        return self.head(h)

    def predict_response(self,z,sigma):
        return self(z,sigma)*sigma.reshape(-1,1,1,1).to(z)*self.norms


    def predict_patch_condition(self,z,sigma):
        """Actual-scale signed condition [B,4,64,64] from a 78x78 noisy tile.
        Use the same noise realization as the central PaDIS input. No detach:
        callers decide whether input gradients are required (e.g. DPS).
        """
        if z.ndim != 4 or z.shape[1:] != (2,64+2*HALO,64+2*HALO):
            raise ValueError('Expected [B,2,78,78] noisy tile with halo')
        return inner(self.predict_response(z,sigma))


def observation(gt,sigma,generator):
    eps=torch.randn(gt.shape,device=gt.device,dtype=gt.dtype,generator=generator)
    return gt+sigma*eps,eps


def train_batch(data,args,rng,device):
    imgs=[]
    h,w=data.shape[-2:]
    p=args.patch
    for _ in range(args.batch):
        i=int(rng.integers(len(data)))
        # Half of the patches are foreground-biased to avoid a background-only shortcut.
        # Others are uniform over the padded field, consistent with padded inference.
        biased=rng.random()<args.foreground_fraction
        for attempt in range(16 if biased else 1):
            pad=0 if biased else args.pad
            t=int(rng.integers(-pad,h+pad-p+1)); l=int(rng.integers(-pad,w+pad-p+1))
            gt=crop_with_halo(data[i],t,l,p)
            if not biased or float(inner(gt).square().sum(0).sqrt().gt(args.foreground_threshold).float().mean())>=.25:
                break
        imgs.append(gt)
    return torch.stack(imgs).to(device)


def sigma_sample(args,gen,device):
    # Exactly original EDM lognormal by default. Optional low-sigma coverage is explicit.
    v=torch.randn((args.batch,1,1,1),device=device,generator=gen)*args.p_std+args.p_mean
    if args.tail_fraction>0:
        pick=torch.rand(v.shape,device=device,generator=gen)<args.tail_fraction
        tail=torch.rand(v.shape,device=device,generator=gen)*(math.log(.1)-math.log(.003))+math.log(.003)
        v=torch.where(pick,tail,v)
    return v.exp()


def load_validation(args):
    items=[]
    for idx in args.val_samples:
        path=Path(args.val_dir)/f'sample_{idx}.pt'
        d=load_pt(path)
        raw=as_complex_images(d['gt'].squeeze(),str(path))
        if len(raw)!=1: raise ValueError(f'{path}: expected one image')
        raw=raw[0]
        h,w=raw.shape
        if h<args.patch or w<args.patch: raise ValueError('Validation image smaller than patch')
        # Use the original fixed ROI for sample 26 if specified, otherwise image center.
        t=args.vis_y if idx==args.vis_sample and args.vis_y is not None else (h-args.patch)//2
        l=args.vis_x if idx==args.vis_sample and args.vis_x is not None else (w-args.patch)//2
        if not (0<=t<=h-args.patch and 0<=l<=w-args.patch): raise ValueError(f'Invalid validation crop {idx}: {t},{l}')
        items.append((idx,t,l,crop_with_halo(raw,t,l,args.patch)))
    return items


def corr(a,b):
    a=a.flatten().double();b=b.flatten().double();a=a-a.mean();b=b-b.mean()
    d=a.norm()*b.norm()
    return float((a*b).sum()/d) if d>1e-15 else float('nan')


def safe_mean(vals):
    a=np.asarray(vals,dtype=float);a=a[np.isfinite(a)]
    return float(a.mean()) if a.size else float('nan')


def metrics(target,pred,mask):
    # All channels in normalized response domain (unit variance target per channel).
    a=target[...,mask]; b=pred[...,mask]
    if a.numel()==0: return [float('nan')]*4
    mse=float((a-b).square().mean()); zero=float(a.square().mean())
    return mse,zero,1-mse/max(zero,1e-15),corr(a,b)


def plot_example(out,step,idx,t,l,seed,sigma,gt,z,actual,pred,raw,clean,j):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Plot one signed response channel; all four saved in NPZ.
    gt,z,actual,pred,raw,clean=[v.detach().cpu().numpy()[0] for v in (gt,z,actual,pred,raw,clean)]
    remain=raw-pred; err=pred-actual
    vnoise=max(float(np.abs(actual[j]).max()),float(np.abs(pred[j]).max()),1e-8)
    vstruct=max(float(np.abs(clean[j]).max()),float(np.abs(remain[j]).max()),1e-8)
    vraw=max(float(np.abs(raw[j]).max()),1e-8)
    gmag=np.sqrt((gt**2).sum(0)); zmag=np.sqrt((z**2).sum(0)); vimg=max(float(gmag.max()),float(zmag.max()),1e-8)
    fig,ax=plt.subplots(2,4,figsize=(15,7.7),layout='constrained')
    items=[('1. GT magnitude (reference)',gmag,0,vimg,'gray'),('2. Noisy magnitude (input)',zmag,0,vimg,'gray'),('3. Observed signed H(z)',raw[j],-vraw,vraw,'RdBu_r'),('4. Noise prediction error',err[j],-vnoise,vnoise,'RdBu_r'),('5. True noise H(n)',actual[j],-vnoise,vnoise,'RdBu_r'),('6. Predicted noise',pred[j],-vnoise,vnoise,'RdBu_r'),('7. True structure H(x)',clean[j],-vstruct,vstruct,'RdBu_r'),('8. H(z) - predicted noise',remain[j],-vstruct,vstruct,'RdBu_r')]
    for a,(title,img,lo,hi,cmap) in zip(ax.flat,items):
        im=a.imshow(img,cmap=cmap,vmin=lo,vmax=hi,interpolation='nearest');a.set_title(title,fontsize=10);a.set_xticks([]);a.set_yticks([]);fig.colorbar(im,ax=a,fraction=.045,pad=.02)
    fig.suptitle(f'Sample {idx} | step {step} | sigma={sigma:g} | seed {seed} | {CHANNEL_NAMES[j]} | crop ({l},{t})\n5 vs 6: noise accuracy; 7 vs 8: structure preservation (signed response, paired scales)',fontsize=12)
    fig.savefig(out/f'sigma_{sigma:g}_{CHANNEL_NAMES[j]}.png',dpi=150);plt.close(fig)


@torch.inference_mode()
def validate(model,items,args,device,step,draw=False):
    model.eval(); rows=[]
    folder=Path(args.out)/'visualizations'/f'step_{step:07d}'
    if draw: folder.mkdir(parents=True,exist_ok=True)
    for sigma_val in args.val_sigmas:
        for idx,t,l,patch in items:
            gt=patch[None].to(device)
            sigma=torch.full((1,1,1,1),sigma_val,device=device)
            for k in range(args.val_seeds):
                seed=args.seed+100000+idx*1009+k
                gen=torch.Generator(device=device).manual_seed(seed)
                z,eps=observation(gt,sigma,gen)
                target=model.response(eps)/model.norms
                pred=model(z,sigma)
                raw=model.response(z)
                # Baselines: no noise predicted; treat all observed difference as noise;
                # and signed high-pass residual after a fixed 3x3 box blur.
                blur=F.avg_pool2d(z,3,stride=1,padding=1,count_include_pad=False)
                base={'model':pred,'zero':torch.zeros_like(target),'all_response':raw/(sigma*model.norms),'box3':model.response(z-blur)/(sigma*model.norms)}
                mask_all=torch.ones((args.patch,args.patch),dtype=torch.bool,device=device)
                mask_fg=inner(gt)[0].square().sum(0).sqrt()>args.foreground_threshold
                for region,mask in [('all',mask_all),('foreground',mask_fg)]:
                    for group,inds in RESPONSE_GROUPS:
                        for method,est in base.items():
                            mse,zmse,gain,r=metrics(inner(target)[:,inds],inner(est)[:,inds],mask)
                            clean=inner(model.response(gt))[:,inds][...,mask]
                            res=inner(raw-sigma*model.norms*est)[:,inds][...,mask]
                            str_mse=float((res-clean).square().mean()) if clean.numel() else float('nan')
                            rows.append(dict(step=step,sigma=sigma_val,sample=idx,seed=seed,region=region,direction=group,method=method,mse=mse,zero_mse=zmse,gain=gain,noise_corr=r,structure_rmse=math.sqrt(str_mse),structure_corr=corr(res,clean) if clean.numel() else float('nan')))
                if draw and idx==args.vis_sample and k==0:
                    actual=inner(sigma*model.response(eps)); p=inner(sigma*model.norms*pred); raw_i=inner(raw); clean=inner(model.response(gt))
                    arrays={key:value[0].cpu().numpy() for key,value in dict(GT=inner(gt),z=inner(z),noise_actual=actual,noise_pred=p,response_raw=raw_i,structure_actual=clean,structure_est=raw_i-p).items()}
                    np.savez_compressed(folder/f'sigma_{sigma_val:g}.npz',**arrays,sigma=sigma_val,seed=seed,x=l,y=t,channels=np.array(CHANNEL_NAMES))
                    for j in range(4):
                        plot_example(folder,step,idx,t,l,seed,sigma_val,inner(gt),inner(z),actual,p,raw_i,clean,j)
    summary=[]
    for sig in args.val_sigmas:
        for region in ('all','foreground'):
            for direction,_ in RESPONSE_GROUPS:
                for method in ('model','zero','all_response','box3'):
                    selected=[r for r in rows if r['sigma']==sig and r['region']==region and r['direction']==direction and r['method']==method]
                    summary.append(dict(step=step,sigma=sig,region=region,direction=direction,method=method,**{key:safe_mean([r[key] for r in selected]) for key in ('mse','zero_mse','gain','noise_corr','structure_rmse','structure_corr')}))
    out=Path(args.out)
    write_csv(out/f'val_detail_{step:07d}.csv',rows)
    write_csv(out/'val_summary.csv',summary,append=True)
    focus=[r for r in summary if r['method']=='model' and r['region']=='foreground' and r['direction']=='all']
    print('Validation (foreground, four channels): sigma | model gain | all_response gain | box3 gain | structure corr',flush=True)
    for r in focus:
        sig=r['sigma']
        baselines={v['method']:v['gain'] for v in summary if v['sigma']==sig and v['region']=='foreground' and v['direction']=='all'}
        print(f'  {sig:g} | {r["gain"]:+.4f} | {baselines["all_response"]:+.4f} | {baselines["box3"]:+.4f} | {r["structure_corr"]:.4f}',flush=True)
    score=safe_mean([r['mse'] for r in focus])
    if not math.isfinite(score): raise ValueError('No valid foreground validation metrics; check GT normalization and threshold')
    model.train(); return score


def write_csv(path,rows,append=False):
    exists=path.exists()
    with path.open('a' if append else 'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));
        if not append or not exists: w.writeheader()
        w.writerows(rows)


def atomic_save(data,path):
    tmp=path.with_suffix('.tmp');torch.save(data,tmp);tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',default=TRAIN);p.add_argument('--val-dir',default=VAL);p.add_argument('--out',default=OUT)
    p.add_argument('--device',default='cuda');p.add_argument('--steps',type=int,default=10000);p.add_argument('--batch',type=int,default=16);p.add_argument('--patch',type=int,default=64);p.add_argument('--pad',type=int,default=64);p.add_argument('--width',type=int,default=32)
    p.add_argument('--lr',type=float,default=1e-3);p.add_argument('--seed',type=int,default=123);p.add_argument('--p-mean',type=float,default=-1.2);p.add_argument('--p-std',type=float,default=1.2);p.add_argument('--sigma-data',type=float,default=.5);p.add_argument('--tail-fraction',type=float,default=0.)
    p.add_argument('--foreground-fraction',type=float,default=.5);p.add_argument('--foreground-threshold',type=float,default=.05)
    p.add_argument('--val-samples',nargs='+',type=int,default=[0,4,8,13,18,22,26,31]);p.add_argument('--val-sigmas',nargs='+',type=float,default=[1,.3,.1,.03,.01,.003]);p.add_argument('--val-seeds',type=int,default=4)
    p.add_argument('--vis-sample',type=int,default=26);p.add_argument('--vis-x',type=int,default=None);p.add_argument('--vis-y',type=int,default=None)
    p.add_argument('--log-every',type=int,default=100);p.add_argument('--eval-every',type=int,default=1000);p.add_argument('--plot-every',type=int,default=2000);p.add_argument('--resume',default=None);p.add_argument('--eval-only',action='store_true');p.add_argument('--threads',type=int,default=4)
    args=p.parse_args()
    if args.patch != 64: p.error("This F4 pilot only supports P64")
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    assert min(args.steps,args.batch,args.patch,args.width,args.log_every,args.eval_every,args.plot_every,args.val_seeds,args.threads)>0
    assert args.pad>=0 and args.p_std>=0 and args.sigma_data>0 and args.lr>0 and all(s>0 for s in args.val_sigmas)
    assert 0<=args.tail_fraction<=1 and 0<=args.foreground_fraction<=1
    assert args.vis_sample in args.val_samples,'vis sample must be in val samples'
    if args.eval_only and not args.resume: p.error('--eval-only requires --resume')
    if (out/'train_log.csv').exists() and not args.resume: raise FileExistsError('Run already exists; use --resume or another --out')
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed);np.random.seed(args.seed)
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; set --device cpu for smoke test')
    if device.type=='cuda': torch.cuda.set_device(device.index or 0);torch.backends.cudnn.benchmark=False
    rng=np.random.default_rng(args.seed);gen=torch.Generator(device=device).manual_seed(args.seed+1)
    model=NoiseResponseEstimator(args.width,args.sigma_data).to(device);opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    step0=0;best=float('inf')
    if args.resume:
        state=load_pt(args.resume);old=state['config']
        if state.get('architecture') != ARCH: raise ValueError('Expected F4 checkpoint; old 16-channel checkpoints are incompatible')
        for key in ('width','sigma_data'):
            if old[key]!=getattr(args,key): raise ValueError(f'Checkpoint mismatch {key}')
        if not args.eval_only:
            for key in ('train','batch','patch','pad','p_mean','p_std','tail_fraction','foreground_fraction','foreground_threshold','seed','lr','val_dir','val_samples','val_sigmas','val_seeds','vis_sample','vis_x','vis_y'):
                if old[key]!=getattr(args,key): raise ValueError(f'Resume config mismatch {key}: {old[key]} vs {getattr(args,key)}')
        model.load_state_dict(state['model']);step0=state['step'];best=state['best']
        if not args.eval_only: opt.load_state_dict(state['optimizer']);rng.bit_generator.state=state['numpy_rng'];gen.set_state(state['noise_rng']);torch.set_rng_state(state['torch_rng'])
    cfg=dict(vars(args),architecture=ARCH);(out/('eval_config.json' if args.eval_only else 'config.json')).write_text(json.dumps(cfg,indent=2,ensure_ascii=False))
    items=load_validation(args)
    print(f'Device={device} | parameters={sum(p.numel() for p in model.parameters()):,} | core={args.patch}, halo={HALO} | batch={args.batch} | tail_fraction={args.tail_fraction}',flush=True)
    if args.eval_only: validate(model,items,args,device,step0,True);return
    data=as_complex_images(load_pt(args.train,mmap=True)['x_est_gt'],args.train)
    h,w=data.shape[-2:]
    if min(h,w)<args.patch: raise ValueError('Training image smaller than patch')
    print(f'Train GT {tuple(data.shape)} {data.dtype}; val samples={args.val_samples}',flush=True)
    if step0>=args.steps: raise ValueError('steps must exceed checkpoint step')
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    start=time.perf_counter();running=0.;count=0
    for step in range(step0+1,args.steps+1):
        gt=train_batch(data,args,rng,device);sigma=sigma_sample(args,gen,device);z,eps=observation(gt,sigma,gen)
        target=model.response(eps)/model.norms
        pred=model(z,sigma)
        loss=F.mse_loss(inner(pred),inner(target))
        if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss at {step}')
        opt.zero_grad(set_to_none=True);loss.backward();grad=nn.utils.clip_grad_norm_(model.parameters(),5.0,error_if_nonfinite=True);opt.step()
        running+=float(loss.detach());count+=1
        if step==step0+1 or step%args.log_every==0 or step==args.steps:
            peak=torch.cuda.max_memory_allocated(device)/2**30 if device.type=='cuda' else 0.
            reserved=torch.cuda.max_memory_reserved(device)/2**30 if device.type=='cuda' else 0.
            row=dict(step=step,loss=running/count,grad_norm=float(grad),peak_alloc_gib=peak,peak_reserved_gib=reserved,elapsed_s=time.perf_counter()-start,sigma_min=float(sigma.min()),sigma_max=float(sigma.max()))
            print(' | '.join(f'{k}={v:.6g}' for k,v in row.items()),flush=True);write_csv(out/'train_log.csv',[row],True);running=0.;count=0
        if step%args.eval_every==0 or step%args.plot_every==0 or step==args.steps:
            draw=step%args.plot_every==0 or step==args.steps
            score=validate(model,items,args,device,step,draw)
            improved=score<best;best=min(best,score)
            state=dict(architecture=ARCH,model=model.state_dict(),optimizer=opt.state_dict(),step=step,best=best,config=cfg,numpy_rng=rng.bit_generator.state,noise_rng=gen.get_state(),torch_rng=torch.get_rng_state())
            atomic_save(state,out/'latest.pt')
            if improved: atomic_save(state,out/'best.pt')
            print(f'checkpoint step={step} val_norm_mse={score:.6f} best={best:.6f}',flush=True)
    print(f'Finished: {out}',flush=True)


if __name__=='__main__': main()
