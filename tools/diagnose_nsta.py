"""Render optional real-DPS diagnostic captures. ROI labels require user-provided coordinates.
Use --roi-json mapping ROI names to [top,left,bottom,right] in the selected patch.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument('capture_dir',type=Path);p.add_argument('--roi-json',type=Path);a=p.parse_args()
    files=sorted(a.capture_dir.glob('diagnostic_sample*_sigma*.pt'))
    if not files:raise FileNotFoundError('No diagnostic captures; use --diagnostic-patch 0 in real DPS')
    rois=json.loads(a.roi_json.read_text()) if a.roi_json else {}; rows=[]
    out=a.capture_dir/'nsta_diagnostics';out.mkdir(exist_ok=True)
    for path in files:
        d=torch.load(path,map_location='cpu',weights_only=True); att=d['attention'][0]; e=d['E'][0]; ani=d['D'][0]; H,W=att.shape[-2:]
        vals={'sigma':d['sigma'],'a_D':d['a_D'].flatten().tolist(),'a_E':d['a_E'].flatten().tolist(),'threshold':d['threshold'].flatten().tolist(),'gain_gt1':float((att>1).float().mean()),'gain_lt1':float((att<1).float().mean()),'anisotropy_contrib_mean':float((d['a_D']*d['D']).mean()),'energy_contrib_mean':float((d['a_E']*d['E'].log1p()).mean()),'rois':{}}
        for name,(t,l,b,r) in rois.items():
            if not 0<=t<b<=H or not 0<=l<r<=W: raise ValueError(f'Invalid ROI {name}')
            region=att[:,t:b,l:r];vals['rois'][name]={'mean_gain':float(region.mean()),'mean_energy':float(e[:,t:b,l:r].mean()),'mean_anisotropy':float(ani[:,t:b,l:r].mean())}
        rows.append(vals)
        fig,ax=plt.subplots(3,att.shape[0],figsize=(24,5),squeeze=False)
        for j,(title,data) in enumerate([('E',e),('D',ani),('A',att)]):
            for k,img in enumerate(data):
                ax[j,k].imshow(img.numpy(),cmap='viridis',vmin=0,vmax=1 if j==1 else 2 if j==2 else None);ax[j,k].axis('off');ax[j,k].set_title(f'{title}{k+1}',fontsize=7)
        fig.suptitle(f"Real DPS sigma={d['sigma']:.5g}");fig.tight_layout();fig.savefig(out/(path.stem+'.png'),dpi=120);plt.close(fig)
    rows.sort(key=lambda r:r['sigma'],reverse=True);(out/'summary.json').write_text(json.dumps(rows,indent=2))
    fig,ax=plt.subplots(3,1,figsize=(9,9),sharex=True)
    for j,k in enumerate(['a_D','a_E','threshold']):
        ax[j].plot([r['sigma'] for r in rows],np.asarray([r[k] for r in rows]),marker='.');ax[j].set_xscale('log');ax[j].invert_xaxis();ax[j].set_ylabel(k)
    fig.tight_layout();fig.savefig(out/'noise_affine_curves.png',dpi=140);plt.close(fig)
    print(out)
if __name__=='__main__':main()
