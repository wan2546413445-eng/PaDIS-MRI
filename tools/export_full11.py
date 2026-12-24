"""CPU-only extraction. Run inside padis_mri. No model inference."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
from pathlib import Path
import csv, hashlib, json, zipfile, tempfile, sys, io
import numpy as np
from scipy.io import savemat,loadmat
from scipy.ndimage import uniform_filter
def structural_similarity(a,b,data_range):
    def f(x):return uniform_filter(x,7)
    u,v=f(a),f(b)
    c,l=(.01*data_range)**2,(.03*data_range)**2
    s=(2*u*v+c)*(2*(49/48)*(f(a*b)-u*v)+l)/((u*u+v*v+c)*((49/48)*(f(a*a)-u*u+f(b*b)-v*v)+l))
    return s[3:-3,3:-3].mean()

ROOT=Path('/mnt/SSD2/wsy/brain对比实验结果')
VAL=ROOT.parent/'brain_multicoil/fastmri_3T_eval/val_t2/32dB'
P=ROOT/'PaDIS-MRI'
IDS=(11,)
# Reference full-image metrics from the supplied 15 CSV snapshot
REF={
  "36": {
    "EDM": [
      32.89802367519003,
      0.8057044313194922,
      0.10199104182081008
    ],
    "FS_DPS": [
      33.51154680038717,
      0.8137803195181903,
      0.09503550171238913
    ],
    "DDfire": [
      35.34415630930587,
      0.880570320346867,
      0.07695828772398022
    ],
    "hash": "0ef37bc0f6e97a40dfa75f873eaf74358fc2914c2bdc5d25d73171ce7150c28f",
    "PaDIS": [
      33.21135442598684,
      0.7789181178135176,
      0.09837743398556047
    ],
    "CoDiP": [
      35.85833206694218,
      0.8776782831617057,
      0.07253483182596085
    ]
  },
  "11": {
    "EDM": [
      39.03570909681307,
      0.9301160895960592,
      0.051765285124062047
    ],
    "FS_DPS": [
      39.13143472445151,
      0.9275108388710628,
      0.051197921375634385
    ],
    "DDfire": [
      40.70760409592722,
      0.9596022110961024,
      0.04270157172689317
    ],
    "hash": "90a114c882eee0f8167084597c22e92aae555d441ed7abd7ba6f194be4b39844",
    "PaDIS": [
      39.48445714390066,
      0.9245796993131624,
      0.0491587926631961
    ],
    "CoDiP": [
      41.82707722037931,
      0.9724655167310817,
      0.037537919987722115
    ]
  },
  "30": {
    "EDM": [
      41.71187445626877,
      0.9515685411189679,
      0.05918550970183929
    ],
    "FS_DPS": [
      42.09815944683881,
      0.9542643658664345,
      0.056611041196770705
    ],
    "DDfire": [
      42.05838069737938,
      0.9463741894453578,
      0.05687089723312469
    ],
    "hash": "0caa97a67437a5cdb42605a07c076d7073644afd0b1874eed833d33c663ba902",
    "PaDIS": [
      42.28577040469219,
      0.9511052677451401,
      0.05540138151802426
    ],
    "CoDiP": [
      44.59323003243842,
      0.9820422759538088,
      0.042476391332020996
    ]
  }
}
def roots(i):
    return dict(EDM=ROOT/'Fastmri-EDM（200）/重建结果/T2/R4',
        FS_DPS=ROOT/f'Ambient-DPS/重建结果/FS-DPS_EDM_R1_1000steps/T2/R4/sample_{i}',
        DDfire=ROOT/f'DDfire-MRI-T2/重建结果/single_seed123/T2/R4/sample_{i}',
        PaDIS=P/'baseline104/实验18_Exp18_E0_10k_R4_s104x10/new3T_T2_all50_R4_s104x10',
        CoDiP=P/f'T2_10000kimg_DPS104x10_smax10_smin0p003_pb49_all50/R4/N104_K10/seed_123/OPA_BSS/sample_{i}')
def arr(x):
    if hasattr(x,'detach'):x=x.detach().cpu().numpy()
    x=np.asarray(x).squeeze()
    if x.shape==(2,384,384):x=x[0]+1j*x[1]
    if x.shape==(384,384,2):x=x[...,0]+1j*x[...,1]
    if x.shape!=(384,384) or not np.isfinite(x).all():raise ValueError(str(x.shape))
    return x
def score(g,x):
    a,b=np.abs(g).astype(float),np.abs(x).astype(float)
    dr=np.ptp(a)
    return np.array([20*np.log10(dr/np.sqrt(np.mean((a-b)**2))),structural_similarity(a,b,data_range=dr),np.linalg.norm(a-b)/np.linalg.norm(a)])
def matches(y,ref):
    return np.all(np.abs(y-np.array(ref))<=[.005,.0002,.0002])
def fetch(d,i,g,ref):
    log=[]
    if not d.is_dir():raise FileNotFoundError(d)
    for name in (f'recon_whole_{i}.npy',f'recon_patch_{i}.npy',f'recon_{i}.npy','recon.npy'):
        for p in sorted(d.rglob(name)):
            if name=='recon.npy' and d.name!=f'sample_{i}' and f'sample_{i}' not in p.parts:continue
            try:
                x=arr(np.load(p,allow_pickle=False));y=score(g,x)
                if matches(y,ref):return x,p,y
                log.append(f'{p} {y}')
            except Exception as e:log.append(f'{p} {e}')
    raise RuntimeError(f'{d} sample {i}, expected {ref}, candidates {log[:5]}')
def main():
    import torch,sigpy as sp
    rows=[];errors=[]
    with tempfile.TemporaryDirectory() as tmp:
        files=[]
        for i in IDS:
            item=REF[str(i)]
            pt=VAL/f'sample_{i}.pt'
            if hashlib.sha256(pt.read_bytes()).hexdigest()!=item['hash']:raise RuntimeError(f'DDfire input hash mismatch: {pt}')
            data=torch.load(pt,map_location='cpu',weights_only=False)
            g=arr(data['gt']);m=arr(data['mask_4'])
            if not np.isin(m,[0,1]).all() or not np.isclose(m.mean(),.25):raise ValueError(f'Invalid R4 mask {i}')
            k=data['ksp'].numpy().copy()
            k[...,::2,:]*=-1;k[...,::2]*=-1
            acs=sp.resize(sp.resize(k,(len(k),24,24)),k.shape)
            scale=float(np.percentile(sp.rss(sp.ifft(acs,axes=(-2,-1)),axes=(0,)),99))
            if not np.isfinite(scale) or scale<=0:raise ValueError('ACS normalization')
            payload=dict(GT=g,mask_R4=m,acs99=scale,sample_id=i)
            dirs=roots(i)
            for model,d in dirs.items():
                try:
                    x,p,y=fetch(d,i,g,item[model])
                    payload[model]=x;payload[model+'_metrics']=np.asarray(item[model])
                    rows.append([i,model,*y,str(p.relative_to(ROOT))])
                    print('[OK]',i,model,y.round(6),flush=True)
                except Exception as e:
                    errors.append(str(e));print('[CHECK]',e)
            f=Path(tmp)/f'T2_R4_sample_{i}.mat'
            savemat(f,payload)
            back=loadmat(f)
            for key in payload:
                if not np.array_equal(np.squeeze(back[key]),np.squeeze(payload[key])):raise RuntimeError(key)
            files.append(f)
        if errors:sys.exit('No package written. Send [CHECK] lines for path/metric review.')
        f=Path(tmp)/'full_metrics.csv'
        with f.open('w',encoding='utf-8-sig',newline='') as stream:
            w=csv.writer(stream);w.writerow(['sample','method','PSNR','SSIM','NRMSE','source']);w.writerows(rows)
        files.append(f)
        dst=ROOT/'T2_R4_full_S11.zip'
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            zpath=Path(td)/dst.name
            with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
                for f in files:z.write(f,f.name)
            with zipfile.ZipFile(zpath) as z:
                if z.testzip() is not None:raise RuntimeError('archive validation')
            if dst.exists():dst=ROOT/('T2_R4_full_S11_'+Path(td).name+'.zip')
            zpath.rename(dst)
        print('[OK] 5/5',dst,round(dst.stat().st_size/2**20,2),'MiB')
if __name__=='__main__':main()
