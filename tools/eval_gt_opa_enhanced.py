"""Validate a trained GT-OPA-Enhanced snapshot using the fixed DPS47x5 protocol."""
import argparse,csv,json,math,os,runpy,subprocess,sys
from pathlib import Path
from statistics import mean,pstdev

REPO=Path(__file__).resolve().parents[1]
IDS=(4,8,22,26)
METRICS=('PSNR','SSIM','NRMSE','FG_PSNR','FG_SSIM','FG_NRMSE')
KEYS=('psnr','ssim','nrmse','espirit_masked_psnr','espirit_masked_ssim','espirit_masked_nrmse')
VAL=Path('/mnt/SSD2/wsy/brain_multicoil/fastmri_3T_eval/val_t1-flair_subsamp/32dB')

def worker():
    # sys.argv contains the original eval_fast flags, without a new argparse layer.
    sys.argv=sys.argv[1:]
    import recon
    original=recon._ve_base_schedule; actual=[]
    def fixed(net,num_sigmas,sigma_min,sigma_max,rho,device):
        levels=original(net,num_sigmas,.003,1.,7.,device)
        actual.append(levels[:-1].detach().cpu().tolist())
        return levels
    recon._ve_base_schedule=fixed
    runpy.run_path('eval_fast/run.py',run_name='__main__')
    assert len(actual)==1 and len(actual[0])==47
    assert abs(actual[0][0]-1)<1e-6 and abs(actual[0][-1]-.003)<1e-6
    out=Path(sys.argv[sys.argv.index('--save_dir')+1])/'evaluate'
    (out/'dps_sigma_schedule.json').write_text(json.dumps(actual[0],indent=2))
    print('Verified 47 x 5, sigma 1 -> .003',flush=True)

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def check_recon(ev,i):
    try:
        p=ev/'recons'/f'recon_patch_{i}.npy'
        if not p.is_file() or p.stat().st_size==0: return False
        l=json.loads((ev/'dps_sigma_schedule.json').read_text())
        if len(l)!=47 or abs(l[0]-1)>1e-6 or abs(l[-1]-.003)>1e-6: return False
        j=json.loads((ev/'comp_plots/results.json').read_text())['per_image'][str(i)]
        for key in KEYS[:3]:
            if not math.isfinite(float(j[key])): return False
        t=json.loads((ev/'timing.json').read_text())
        return math.isfinite(float(t['reconstruction_seconds'] if t.get('reconstruction_seconds') is not None else t['recon_seconds_per_sample'][str(i)]))
    except (OSError,ValueError,KeyError,TypeError): return False

def read_fg(ev,i):
    j=json.loads((ev/'comp_plots_espirit/results.json').read_text())['per_image'][str(i)]
    values=[float(j[k]) for k in KEYS]
    assert all(map(math.isfinite,values))
    return dict(zip(METRICS,values))

def run_log(cmd,path,env):
    # Preserve carriage returns used by tqdm; do not decode or iterate by line.
    with path.open('wb') as f:
        p=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        with p.stdout:
            while True:
                chunk=os.read(p.stdout.fileno(),8192)
                if not chunk:
                    break
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
                f.write(chunk)
                f.flush()
        if p.wait(): raise subprocess.CalledProcessError(p.returncode,cmd)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',type=Path,required=True);ap.add_argument('--lambda',dest='lam',required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--gpu',default='4');a=ap.parse_args()
    os.chdir(REPO);model=a.model.resolve();root=a.output.resolve();assert model.is_file()
    root.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,MPLBACKEND='Agg',PYTHONUNBUFFERED='1',PADIS_PATCH_BATCH='49',PADIS_PATCH_CHECKPOINT='0')
    env['PYTHONPATH']=os.pathsep.join([str(REPO),str(REPO/'train/padis-mri'),str(REPO/'eval'),env.get('PYTHONPATH','')])
    for k in ('NOISE_DIR','NOISE_COVARIANCE','NOISE_COMPLEX_VAR'): env.pop(k,None)
    cpu=dict(env,CUDA_VISIBLE_DEVICES='')
    rows=[]; summaries=[]; paired=[]
    with (REPO/'tools/gt_opa_enhanced_reference_N4.csv').open() as f: refs=list(csv.DictReader(f))
    for mask in (4,7):
        group=root/f'R{mask}'
        for i in IDS:
            dest=group/f'sample_{i}'; ev=dest/'evaluate'
            config=dict(model=str(model),lam=a.lam,mask=mask,sample=i,steps=47,inner=5,sigma_max=1,sigma_min=.003,rho=7,zeta=3,seed=123)
            marker=dest/'requested_config.json'
            matched=marker.is_file() and json.loads(marker.read_text())==config
            if not (matched and check_recon(ev,i)):
                if dest.exists():
                    import tempfile
                    backup=Path(tempfile.mkdtemp(prefix=f'incomplete_{i}_',dir=group));dest.rename(backup/'previous')
                dest.mkdir(parents=True,exist_ok=True);marker.write_text(json.dumps(config,indent=2))
                run_log([sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--mode','dps','--steps','47','--inner_loops','5','--seed','123','--zeta','3.0','--image_size','384','--pad','64','--psize','64','--mask_select',str(mask),'--model_path',str(model),'--val_dir',str(VAL),'--sample_indices',str(i),'--save_dir',str(dest)],dest/'run.log',env)
            assert check_recon(ev,i),f'Invalid DPS output: {ev}'
            try: m=read_fg(ev,i)
            except (OSError,ValueError,KeyError,TypeError,AssertionError):
                run_log([sys.executable,'-u','eval/post_eval_espirit.py','--recon-dir',str(ev/'recons'),'--val-dir',str(VAL),'--plot-dir',str(ev/'comp_plots_espirit'),'--mask-select',str(mask),'--json-basename','results'],dest/'espirit.log',cpu)
                m=read_fg(ev,i)
            timing=json.loads((ev/'timing.json').read_text());t=timing.get('reconstruction_seconds');t=timing['recon_seconds_per_sample'][str(i)] if t is None else t
            rows.append(dict(Method='GT-OPA-Enhanced'+a.lam,lambda_overlap=float(a.lam),R=mask,Sample=i,**m,Time=float(t),Source=str(dest),Checkpoint=str(model)))
        current=[r for r in rows if r['R']==mask]
        for label in ('E0','OPA1.25'):
            ref={int(r['Sample']):r for r in refs if int(r['R'])==mask and r['Method']==label}
            assert set(ref)==set(IDS)
            for k in METRICS:
                d=[r[k]-float(ref[r['Sample']][k]) for r in current]
                wins=sum(x<0 if 'NRMSE' in k else x>0 for x in d)
                paired.append(dict(Method='GT-OPA-Enhanced'+a.lam,lambda_overlap=float(a.lam),R=mask,Reference=label,Metric=k,Delta_mean=mean(d),Delta_std=pstdev(d),Wins=wins,N=len(d)))
        s=dict(Method='GT-OPA-Enhanced'+a.lam,lambda_overlap=float(a.lam),R=mask,N=len(current),kimg=1000)
        for k in METRICS:
            v=[r[k] for r in current];s[k+'_mean']=mean(v);s[k+'_std']=pstdev(v)
        s['Time_mean']=mean(r['Time'] for r in current);summaries.append(s)
        write_csv(group/'per_image.csv',current)
        print(json.dumps(s,indent=2),flush=True)
    write_csv(root/'per_image.csv',rows);write_csv(root/'summary.csv',summaries);write_csv(root/'paired_vs_baseline.csv',paired)
    print('Completed:',root,flush=True)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker': worker()
    else: main()
