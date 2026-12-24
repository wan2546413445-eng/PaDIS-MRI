#!/usr/bin/env python3
"""Export the five completed Knee35 R7 shared-protocol experiments. CPU only.
Uses the project's existing knee_metrics.py; never renormalizes or masks images.
"""
import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
from scipy.io import savemat
from skimage.metrics import structural_similarity

BASE = Path('/mnt/SSD2/wsy/PaDIS-MRI')
RECON = BASE.parent / 'Knee-MRI-Recon'
METHODS = ('FastMRI-EDM', 'PaDIS-MRI', 'OPA', 'CM-RED', 'HFS-SDE400')
REGIONS = ('full384', 'center320')
KEYS = ('psnr', 'ssim', 'nrmse')
TOL = dict(psnr=5e-4, ssim=1e-5, nrmse=1e-6)
DEFAULTS = (
    RECON / 'FastMRI-EDM_200/DPS47x5_zeta6/R7',
    RECON / 'PaDIS-MRI_E0_5003kimg/DPS47x5_zeta6/R7',
    RECON / 'OPA_5000kimg/DPS47x5_zeta6/R7',
    RECON / 'CM-RED_2026_ISBI/Knee35_CM_Knee/Shared384/R7',
    RECON / 'HFS-SDE_400_TMI/Shared384/R7',
)


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def read_csv(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def preflight(roots):
    records = {}
    for method, root in zip(METHODS, roots):
        cm = method == 'CM-RED'
        csvpath = root / ('per_image.csv' if cm else 'evaluate/metrics/per_image.csv')
        folder = root / ('recons' if cm or method == 'HFS-SDE400' else 'evaluate/recons')
        rows = read_csv(csvpath)
        ids = [int(r['sample' if cm else 'sample_id']) for r in rows]
        require(len(ids) == 35 and set(ids) == set(range(35)), f'{method}: incomplete or duplicate cohort: {ids}')
        records[method] = {}
        for i, r in zip(ids, rows):
            p = folder / f'recon_patch_{i}.npy'
            require(p.is_file(), f'{method}: missing {p}')
            if cm:
                cfg=json.loads((root/f'sample_{i:02d}/sample_config.json').read_text())
                require(cfg['sample']==i and cfg['mask_sha256']=='467d28a8b08d38d5e8f12aeabd6b4b2aa8d829520ead8a69d810b2867b71f847' and abs(cfg['actual_R']-384/54)<1e-6, f'CM-RED sample {i}: wrong mask')
            if not cm:
                require(int(r['mask']) == 7, f'{method} sample {i}: wrong R')
            ref = {k+'_'+v: float(r[('Recon_' if cm else '')+k+'_'+v]) for v in REGIONS for k in KEYS}
            zref = {k+'_'+v: float(r[('ZF_' if cm else 'zf_')+k+'_'+v]) for v in REGIONS for k in KEYS}
            records[method][i] = (p, csvpath, ref, zref, r)
        print(f'Preflight {method}: 35/35 | {folder}', flush=True)
    return records


def check_metrics(computed, reference, label):
    for v in REGIONS:
        for k in KEYS:
            key = k+'_'+v
            a,b = computed[key], reference[key]
            require(a == b or (np.isfinite([a,b]).all() and abs(a-b) <= TOL[k]),
                    f'{label} {key}: computed={a} saved={b}; stop, check input/scale')


def make_fields(km, g, r, z, ref):
    # km.mag converts to float64/complex128 first, exactly as formal Knee metrics.
    gm, rm, zm = map(km.mag, (g,r,z))
    fields = dict(gt_norm=gm, recon_norm=rm, zf_norm=zm,
                  gt_complex=np.squeeze(g), recon_complex=np.squeeze(r), zf_complex=np.squeeze(z),
                  err_abs=np.abs(rm-gm), display_vmax=float(np.percentile(gm,99.5)),
                  images_are_normalized=1, normalization='existing stored ACS99 scale; no further division',
                  data_range=float(np.ptp(gm)))
    for region in REGIONS:
        a,b,c = [km.crop(x,region) for x in (gm,rm,zm)]
        dr = float(np.ptp(a))
        score, mp = structural_similarity(a,b,data_range=dr,full=True)
        require(abs(score-ref['ssim_'+region]) <= TOL['ssim'], 'SSIM map/scalar mismatch')
        prefix = 'full' if region == 'full384' else 'center320'
        fields.update({prefix+'_ssim_map':mp, prefix+'_data_range':dr})
        fields.update({prefix+'_'+k:ref[k+'_'+region] for k in KEYS})
        if region == 'center320':
            fields.update(gt_center320=a, recon_center320=b, zf_center320=c, err_abs_center320=np.abs(b-a))
    return fields


def atomic_mat(path, fields):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.mat',delete=False) as f:
        tmp=Path(f.name)
    try:
        savemat(str(tmp),fields,do_compression=True,oned_as='row')
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def select_cases(rows):
    # Select on Center-320 (predeclared main view). Exclude no cases from cohort stats.
    # Prefer examples where OPA beats all four comparisons on all 3 regional metrics.
    by = {(r['sample_id'],r['method']):r for r in rows}
    ranking=[]
    for i in range(35):
        o=by[i,'OPA']; e=by[i,'PaDIS-MRI']; others=[by[i,m] for m in METHODS if m!='OPA']
        gain=o['psnr_center320']-e['psnr_center320']
        lead=o['psnr_center320']-max(r['psnr_center320'] for r in others)
        all_win=all(o['psnr_center320']>r['psnr_center320'] and o['ssim_center320']>r['ssim_center320'] and o['nrmse_center320']<r['nrmse_center320'] for r in others)
        ranking.append(dict(sample_id=i,opa_minus_e0_center_psnr=gain,opa_minus_best_other_center_psnr=lead,
                            opa_minus_e0_full_psnr=o['psnr_full384']-e['psnr_full384'],all_metrics_win=int(all_win)))
    median=float(np.median([r['opa_minus_e0_center_psnr'] for r in ranking]))
    preferred=[r for r in ranking if r['all_metrics_win'] and r['opa_minus_e0_center_psnr']>0]
    pool=preferred if len(preferred)>=2 else [r for r in ranking if r['opa_minus_e0_center_psnr']>0]
    require(len(pool)>=2,'Fewer than two positive-gain cases; choose manually after inspecting ranking')
    strong=max(pool,key=lambda r:(r['opa_minus_e0_center_psnr'],r['opa_minus_best_other_center_psnr'],-r['sample_id']))
    typical=min((r for r in pool if r!=strong),key=lambda r:(abs(r['opa_minus_e0_center_psnr']-median),-r['opa_minus_best_other_center_psnr'],r['sample_id']))
    return sorted(ranking,key=lambda r:-r['opa_minus_e0_center_psnr']),[strong['sample_id'],typical['sample_id']],median,len(preferred)>=2


def write_csv(p, rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--padis-root',type=Path,default=Path('/mnt/SSD/wsy/projects/PaDIS-MRI-main'))
    p.add_argument('--val-dir',type=Path,default=Path('/mnt/SSD2/wsy/knee_multicoil/fastmri_3T_eval/val_knee/32dB'))
    p.add_argument('--out-root',type=Path,default=BASE/'PaDIS-MRI-matlab/Knee')
    for name,default in zip(('edm','e0','opa','cmred','hfs'),DEFAULTS):
        p.add_argument('--'+name+'-root',type=Path,default=default)
    p.add_argument('--dry-run',action='store_true');p.add_argument('--overwrite',action='store_true')
    a=p.parse_args(); roots=[getattr(a,n+'_root') for n in ('edm','e0','opa','cmred','hfs')]
    sys.path[:0]=[str(a.padis_root/'eval'),str(a.padis_root)]
    import knee_metrics as km
    cohort=km.cohort(a.val_dir,None)
    records=preflight(roots)
    for root in [a.val_dir,*roots]:
        km.protect(a.out_root,root)
    # Match the actual formal checkpoint and posterior metadata for the three DPS runs.
    manifest_sha=km.sha(a.val_dir/'manifest_knee35.csv')
    expected_hashes=['8a2fa96b4236cf0b253f161a79e3bda2b496169b8c121484f64a5f3ed5c56043','5ba293bdf0ee773c419c21e47f43445c365d8f296fbaa2b61ed2668558585be3','96cfabd4441ac675a4e5388f808410fffaa0ce516ff94cdd648f62a149adcc45']
    for root,sha in zip(roots[:3],expected_hashes):
        c=km.read(root/'run_config.json'); ck=km.read(root/'checkpoint_info.json')
        require(c['manifest_sha256']==manifest_sha and c['mask']==7 and c['status']=='complete' and c['complete35'],f'Wrong/incomplete run: {root}')
        require(ck['sha256']==sha,f'Wrong checkpoint: {root}')
        for k,v in dict(num_steps=47,inner_loops=5,sigma_min=.003,sigma_max=1.,rho=7.,zeta=6.,seed=123).items():
            require(c['posterior'][k]==v,f'Wrong {k}: {root}')
    cmcfg=km.read(roots[3].parent.parent/'run_config.json')
    require(cmcfg['manifest_sha256']==manifest_sha and cmcfg['checkpoint_sha256']=='1dd60eb3feaab9e4b1d73d997530f3f2b66f78d4b87e88336161d5828f604dd8','Wrong CM-RED cohort/checkpoint')
    for row in cohort:
        i=row['sample_id']; require((a.val_dir/f'sample_{i}.pt').is_file(),f'Missing PT {i}')
        for m in METHODS:
            path=a.out_root/m/'R7'/f'sample_{i}.mat'
            require(a.overwrite or not path.exists(),f'Exists: {path}; use --overwrite intentionally')
            raw=records[m][i][4]
            if m!='CM-RED':
                require(raw['source_filename']==row['source_filename'] and int(raw['original_sample_id'])==row['original_sample_id'],f'Manifest row mismatch {m} {i}')
    if a.dry_run:
        print('Preflight OK: 175 MAT files; no files written.');return
    a.out_root.mkdir(parents=True,exist_ok=True)
    rows=[]
    for row in cohort:
        i=row['sample_id'];d=km.sample(a.val_dir,i)
        g=d['gt'].numpy(); z=km.cpu_zf(d,7); mask=d['mask_7'].numpy().squeeze()
        zmetrics=km.evaluate(g,z)
        for m in METHODS:
            source,scorepath,ref,zref,_=records[m][i]
            r=np.load(source,allow_pickle=False)
            check_metrics(km.evaluate(g,r),ref,f'{m} {i}')
            check_metrics(zmetrics,zref,f'{m} {i} ZF')
            fields=make_fields(km,g,r,z,ref)
            fields.update(schema_version='knee_shared384_mat_v1',sample_index=i,method_label=m,dataset_label='Knee',mask_select=7,
                          mask=mask,mask_sha256=km.HASH[7],source_sample_pt=str(a.val_dir/f'sample_{i}.pt'),source_recon=str(source),source_metrics_csv=str(scorepath),source_filename=row['source_filename'],
                          original_sample_id=row['original_sample_id'],center_crop_python=np.array([32,352]),metrics_source='saved_csv_verified',display_percentile=99.5)
            atomic_mat(a.out_root/m/'R7'/f'sample_{i}.mat',fields)
            rows.append(dict(sample_id=i,method=m,**ref))
        print(f'[{i+1:02d}/35] sample_{i}: 5/5 MAT saved, all metrics verified',flush=True)
    write_csv(a.out_root/'metrics_R7.csv',rows)
    ranks,ids,median,strict=select_cases(rows)
    write_csv(a.out_root/'representative_ranking_R7.csv',ranks)
    (a.out_root/'selected_samples_R7.txt').write_text('\n'.join(map(str,ids))+'\n')
    (a.out_root/'selection_R7.json').write_text(json.dumps(dict(sample_ids=ids,median_opa_minus_e0_center_psnr=median,prefer_all_metrics_win=strict,rule='largest OPA-E0 Center PSNR gain and closest-to-cohort-median positive gain; prefer all-metric wins vs all methods when >=2'),indent=2))
    print('Full-384 / Center-320 metrics (mean ± population std):')
    for m in METHODS:
        q=[r for r in rows if r['method']==m]
        for v in REGIONS:
            print(m,v,' | '.join(f'{k} {np.mean([r[k+"_"+v] for r in q]):.4f} ± {np.std([r[k+"_"+v] for r in q]):.4f}' for k in KEYS))
    print(f'Selected: {ids} (strong gain, typical gain); review ranking and images before using in slides.')
    print('Done: 175 MAT files ->',a.out_root)

if __name__=='__main__': main()
