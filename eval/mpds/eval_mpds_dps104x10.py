"""T2 MPDS only. python -u eval/mpds/eval_mpds_dps104x10.py --gpu 1"""
import argparse, csv, hashlib, json, math, os, statistics, subprocess, sys, time, runpy
from pathlib import Path
HERE = Path(__file__).resolve()
BASE = Path('/mnt/SSD2/wsy')
TAG = 'CoDiP_MPDS_lam1p25_beta0p5_5000kimg'
RUN = BASE/'PaDIS-MRI/PaDIS-MRI-runs/CoDiP_MPDS'/TAG/('00001-'+TAG)
DEFAULT = RUN/'network-snapshot-005000.pkl'
OUT = BASE/'brain对比实验结果/PaDIS-MRI/CoDiP_MPDS_T2'
VAL = BASE/'brain_multicoil/fastmri_3T_eval/val_t2/32dB'
PILOT = '26,0,4,8,13,18,22,31'
def check(ok, msg):
    if not ok: raise ValueError(msg)
def read(p):
    return json.loads(p.read_text(encoding='utf-8'))
def write(p,x):
    temp=p.with_suffix('.json.tmp')
    temp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False), encoding='utf-8')
    temp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024**2),b''): h.update(chunk)
    return h.hexdigest()
def validate(src,label,k):
    check(src.name==f'network-snapshot-{k:06d}.pkl' and src.is_file(),
          f'未找到指定的未融合 EMA：{src}。检查训练进度和运行编号，不会自动改用其他权重。')
    c=read(src.parent/'training_options.json')
    n,l=c['network_kwargs'],c['loss_kwargs']
    check(n.get('model_channels')==128 and n.get('channel_mult')==[2,2,2] and
          n.get('lsc_branches')==3 and n.get('balanced_lsc') and n.get('lsc_scale_shift')
          and not n.get('ms_ncdc') and not n.get('use_fp16'), '需要原版 C128 BSS-LSC FP32')
    check(all(l.get(key)==v for key,v in dict(lambda_overlap=1.25,active_patch_size=64,
          noise_mode='independent',pair_geometry='identical',alignment_mode='symmetric',
          spatial_weight_mode='uniform',consistency_weight='uniform').items()), 'PDC 配置不匹配')
    check(label=='MPDS' and l['class_name']=='training.patch_mpds_loss.MPDS_EDMLoss' and l.get('mpds_beta')==0.5,'仅接受 MPDS β=0.5')
    return c
def prepare(src,folder):
    folder.mkdir(parents=True,exist_ok=True)
    dst=folder/'ema-fused.pkl'
    marker=folder/'verified.json'
    keys={str(p):sha(p) for p in (src,Path('tools/fuse_lsc.py'),Path('tools/verify_bss_lsc.py'),Path('train/padis-mri/training/networks.py'))}
    if dst.exists() and marker.exists() and read(marker)==dict(keys=keys,fused=sha(dst)):
        print('复用已验证的融合权重', dst, flush=True)
        return dst
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    if not dst.exists():
        subprocess.run([sys.executable,'tools/fuse_lsc.py',src,dst],env=env,check=True)
    subprocess.run([sys.executable,'tools/verify_bss_lsc.py',src,dst],env=env,check=True)
    write(marker,dict(keys=keys,fused=sha(dst)))
    return dst

def verify_schedule(levels,N):
    check(len(levels)==N+1 and levels[-1]==0,'日程长度或终止零异常')
    for j,x in enumerate(levels[:-1]):
        t=(10**(1/7)+j/(N-1)*(.003**(1/7)-10**(1/7)))**7
        check(math.isclose(x,t,rel_tol=2e-5,abs_tol=1e-7),f'第 {j} 层 σ={x}，预期 {t}')
def worker(stage,folder):
    c=read(folder/'request.json')
    i,r,N,K=c['sample'],c['mask'],c['steps'],c['inner']
    ev=folder/'evaluate'
    import recon, utils
    if stage=='metrics':
        if not Path('eval/post_eval_espirit.py').exists():
            # Keep the official Full metric calculation, omit the paired ESPIRiT plots.
            import paired_recon_views as views
            views.foreground_results=lambda *a,**kw: {}
            views.save_views=lambda *a,**kw: None
        utils.post_eval_normalize(recon_dir=str(ev/'recons'),val_dir=c['val'],
            plot_dir=str(ev/'comp_plots'),mask_select=r)
        return
    import torch
    check(torch.cuda.is_available(),'CUDA 不可用')
    original=recon._ve_base_schedule
    seen=[]
    def capture(net,num_sigmas,sigma_min,sigma_max,rho,device):
        x=original(net,num_sigmas,sigma_min,sigma_max,rho,device)
        levels=x.detach().cpu().tolist()
        verify_schedule(levels,N)
        seen.append(levels)
        print(f'校验通过：{N}×{K}，σ={levels[0]:g} → {levels[-2]:g}，终止零',flush=True)
        return x
    recon._ve_base_schedule=capture
    # 原 run.py 在写好重建数组、timing 和 config 后才调用评分。
    # 先保存完成标记，交给独立进程评分，以便评分中断后重试。
    def defer(**kw):
        check(len(seen)==1,'未捕获唯一 DPS 日程，请检查本地 eval/recon.py')
        check((ev/'timing.json').exists() and (ev/'recons'/f'recon_patch_{i}.npy').exists(),'缺少重建结果')
        write(ev/'dps_sigma_schedule.json',seen[0][:-1])
        write(folder/'reconstructed.json',dict(peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
             peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30))
    utils.post_eval_normalize=defer
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    sys.argv=['eval_fast/run.py','--mode','dps','--steps',str(N),'--inner_loops',str(K),
              '--seed','123','--zeta','3.0','--image_size','384','--pad','64','--psize','64',
              '--mask_select',str(r),'--model_path',c['model'],'--val_dir',c['val'],
              '--sample_indices',str(i),'--save_dir',str(folder)]
    runpy.run_path('eval_fast/run.py',run_name='__main__')
    check((folder/'reconstructed.json').exists(),'未确认重建完成')
def call(stage,folder):
    # 保留前台终端和 tqdm，评分使用独立进程。
    subprocess.run([sys.executable,'-u',HERE,'__worker',stage,folder],check=True)
def score(folder,c):
    i=str(c['sample'])
    e=folder/'evaluate'
    verify_schedule(read(e/'dps_sigma_schedule.json')+[0],c['steps'])
    row=dict(model=c['label'],mask=c['mask'],sample=int(i))
    for prefix,sub,key in [('full','comp_plots',''),('fg','comp_plots_espirit','espirit_masked_')]:
        if prefix=='fg' and not Path('eval/post_eval_espirit.py').is_file():continue
        obj=read(e/sub/'results.json')['per_image'][i]
        for m in ('psnr','ssim','nrmse'): row[prefix+'_'+m]=float(obj[key+m])
    row['seconds']=float(read(e/'timing.json')['recon_seconds_per_sample'][i])
    row.update(read(folder/'reconstructed.json'))
    check(all(math.isfinite(v) for k,v in row.items() if k!='model'),'非有限指标')
    return row
def one(folder,c):
    folder.mkdir(parents=True,exist_ok=True)
    ev=folder/'evaluate'
    if (folder/'request.json').exists():
        check(read(folder/'request.json')==c,'配置或数据变化，请用 --out 新目录')
    write(folder/'request.json',c)
    if not (folder/'reconstructed.json').exists():
        if ev.exists(): ev.rename(folder/('partial_'+str(time.time_ns())))
        call('recon',folder)
    else: print('已有重建，跳过 DPS',flush=True)
    check((ev/'recons'/f"recon_patch_{c['sample']}.npy").is_file(),'重建文件缺失，请先移动该样本目录再重试')
    target='comp_plots_espirit' if Path('eval/post_eval_espirit.py').is_file() else 'comp_plots'
    if not (folder/'scored.json').exists() or not (ev/target/'results.json').is_file():
        call('metrics',folder)
    row=score(folder,c)
    write(folder/'scored.json',row)
    return row
def table(p,rows):
    if not rows: return
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(p)
def report(folder,rows):
    table(folder/'per_image.csv',rows)
    summary=[];groups={}
    for x in rows: groups.setdefault((x['mask'],x['model']),[]).append(x)
    for (r,name),xx in groups.items():
        s=dict(mask=r,model=name,n=len(xx))
        for k in xx[0]:
            if k in ('sample','model','mask'): continue
            vals=[x[k] for x in xx]
            s[k+'_mean']=statistics.mean(vals);s[k+'_std']=statistics.pstdev(vals)
            if k.startswith('peak'):s[k+'_max']=max(vals)
        summary.append(s)
    table(folder/'summary.csv',summary)
    return summary
def ids(s):
    values=[int(i) for i in s.split(',')]
    check(len(values)==len(set(values)) and min(values)>=0,'样本或掩膜编号有重复或负值')
    return values
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,required=True,help='明确选择非零物理卡号')
    parser.add_argument('--ckpt',type=Path,default=DEFAULT,help='指定 MPDS 未融合 EMA')
    parser.add_argument('--val',type=Path,default=VAL)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--samples',default=PILOT,help='逗号分隔或 all（0–49）')
    parser.add_argument('--masks',default='7,4,10',help='逗号分隔')
    parser.add_argument('--check',action='store_true',help='只核对数据路径、配置和 CPU 融合，不启动重建')
    a=parser.parse_args()
    check(a.gpu>0, '禁用物理卡 0')
    os.chdir(HERE.parents[2])
    samples=list(range(50)) if a.samples=='all' else ids(a.samples)
    masks=ids(a.masks)
    check(set(masks)<={4,7,10} and max(samples)<50,'仅支持 R4/R7/R10、T2 索引 0–49')
    n,k=104,10
    root=Path.cwd().resolve()
    for p in ('eval_fast/run.py','eval/recon.py','eval/utils.py','eval/denoise_padding.py','eval/paired_recon_views.py','train/padis-mri/training/patch_mpds_loss.py','tools/fuse_lsc.py','tools/verify_bss_lsc.py'):
        check(Path(p).is_file(),'请在完整项目根目录运行，缺少 '+p)
    fg=Path('eval/post_eval_espirit.py').is_file()
    if not fg: print('警告：本地缺少 eval/post_eval_espirit.py，仅算 Full。恢复后重跑相同命令可补 FG。',flush=True)
    os.environ.update(PYTHONPATH=os.pathsep.join([str(root),str(root/'train/padis-mri'),str(root/'eval'),os.environ.get('PYTHONPATH','')]),
        PADIS_PATCH_BATCH='49',PADIS_PATCH_CHECKPOINT='0',MPLBACKEND='Agg',PYTHONUNBUFFERED='1')
    for key in ('NOISE_DIR','NOISE_COVARIANCE','NOISE_COMPLEX_VAR','PYTHONOPTIMIZE'):os.environ.pop(key,None)
    sources={'MPDS':a.ckpt.resolve()}
    validate(sources['MPDS'],'MPDS',5000)
    val=a.val.resolve()
    for i in samples:
        check((val/f'sample_{i}.pt').is_file(),f'缺少 T2 sample_{i}.pt，检查 {val}')
    print(f'T2 | R{masks} | samples={samples} | {n}×{k} | σ 10→0.003 | PB49 | seed 123 | ζ=3 | GPU {a.gpu}')
    if not a.check:
        def query(field):
            return subprocess.check_output(['nvidia-smi','-i',str(a.gpu),field,'--format=csv,noheader,nounits'],text=True).strip()
        uuid=query('--query-gpu=uuid')
        check(uuid.startswith('GPU-'),'未找到指定卡')
        busy=query('--query-compute-apps=pid')
        check(not busy,f'卡 {a.gpu} 当前有计算进程 {busy}，未启动或终止任何任务。空闲后重跑。')
        os.environ['CUDA_VISIBLE_DEVICES']=uuid
    out=a.out.resolve()/f'5000kimg_N{n}_K{k}_smax10_smin0p003_pb49_seed123'
    code=hashlib.sha256(''.join(sha(Path(p)) for p in ['eval_fast/run.py','eval/recon.py','eval/denoise_padding.py','eval/utils.py','eval/evaluator_fixed_seed123.py','eval/paired_recon_views.py']).encode()).hexdigest()
    models={}
    for label,src in sources.items():
        print(label,src,flush=True)
        digest=sha(src)
        model=prepare(src,a.out.resolve()/'fusion'/digest[:20])
        models[label]=dict(label=label,source=str(src),model=str(model),sha256=digest,
            steps=n,inner=k,seed=123,patch_batch=49,zeta=3.,sigma_max=10.,sigma_min=.003,rho=7,
            val=str(val),eval_sha256=code)
    if a.check:
        print('预检完成，未执行重建。');return
    token=hashlib.sha256(json.dumps([models,samples,masks],sort_keys=True).encode()).hexdigest()[:12]
    folder=out/'reports'/('FG_Full' if fg else 'Full_only')/token
    folder.mkdir(parents=True,exist_ok=True)
    print('汇总目录',folder,flush=True)
    write(folder/'protocol.json',dict(models=models,masks=masks,samples=samples,espirit=sha(Path('eval/post_eval_espirit.py')) if fg else None))
    rows=[];fail=[]
    total=len(samples)*len(masks)*len(models)
    for r in masks:
        for i in samples:
            sample=val/f'sample_{i}.pt'
            for label,m in models.items():
                job=out/label/m['sha256'][:16]/f'R{r}'/f'sample_{i}'
                c=dict(m,mask=r,sample=i,data_size=sample.stat().st_size,data_mtime=sample.stat().st_mtime_ns)
                print(f'\n[{len(rows)+len(fail)+1}/{total}] {label} R{r} s{i} | {job}',flush=True)
                try:
                    row=one(job,c)
                except subprocess.CalledProcessError as err:
                    if not (job/'reconstructed.json').exists() or err.returncode in (-2,130): raise
                    fail.append(dict(model=label,mask=r,sample=i,error=str(err)))
                    write(folder/'failed_metrics.json',fail)
                    print('评分失败，已保留重建。重跑相同命令可补算。',err,flush=True)
                    if len(fail)>=2 and not rows: raise
                    continue
                rows.append(row)
                print(f"FG {row.get('fg_psnr',float('nan')):.4f} | Full {row['full_psnr']:.4f} dB | {row['seconds']:.1f}s | allocated {row['peak_allocated_GiB']:.2f} GiB",flush=True)
                summary=report(folder,rows)
    write(folder/'failed_metrics.json',fail)
    if rows:
        for s in summary:print(f"{s['model']} R{s['mask']} n={s['n']} FG {s.get('fg_psnr_mean',float('nan')):.4f} Full {s['full_psnr_mean']:.4f} dB")
    print(f'完成 {len(rows)}/{total}，汇总目录 {folder}')
    if fail:raise SystemExit('存在未评分样本，见 failed_metrics.json')
if __name__=='__main__':
    try:
        if sys.argv[1:2]==['__worker']:worker(sys.argv[2],Path(sys.argv[3]))
        else: main()
    except KeyboardInterrupt:raise SystemExit('已中止，已完成的样本保留。')
    except (ValueError,OSError,subprocess.CalledProcessError) as e:raise SystemExit(str(e))
