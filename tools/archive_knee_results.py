#!/usr/bin/env python3
"""Move only the identified Knee experiments. Default is read-only preflight.
Preserve run metadata and repair symlinks inside moved directories.
"""
import argparse
import os
from pathlib import Path
import subprocess
import re
import sys


def plan(home):
    old = home/'PaDIS-MRI/PaDIS-MRI-recon/new_data/Knee_generalization'
    cm = home/'External-MRI-Diffusion/CM_RED_2026'
    dst = home/'Knee-MRI-Recon'
    formal = old/'Knee35_DPS47x5_zeta6'
    moves = [(formal/s, dst/t/'DPS47x5_zeta6') for s,t in [
        ('FastMRI_EDM','FastMRI-EDM_200'),('E0','PaDIS-MRI_E0_5003kimg'),('OPA','OPA_5000kimg')]]
    moves += [
        (formal/'E0_vs_OPA', dst/'analysis/E0_vs_OPA_DPS47x5_zeta6'),
        (old/'Knee35_HFS_SDE400_shared_mask/HFS_SDE/R7', dst/'HFS-SDE_400_TMI/Shared384/R7'),
        (old/'HFS_Native320_OfficialMask', dst/'HFS-SDE_400_TMI/Native320_OfficialMask_smoke'),
        (cm/'Knee35_CM_Knee', dst/'CM-RED_2026_ISBI/Knee35_CM_Knee'),
        (cm/'Knee35_CM_Knee_Native_GPU', dst/'CM-RED_2026_ISBI/Knee35_CM_Knee_Native_GPU'),
        (cm/'Knee', dst/'CM-RED_2026_ISBI/exploratory/single_sample'),
        (cm/'data_cache/Knee35_Native320_GaussianR7', dst/'data_cache/CM-RED/Knee35_Native320_GaussianR7'),
        (cm/'data_cache/Knee35_Native320_GaussianR7_GPU', dst/'data_cache/CM-RED/Knee35_Native320_GaussianR7_GPU'),
    ]
    for name in ['Knee_DPS47x5_smoke', *[f'Knee_DPS47x5_zeta{i}' for i in (1,2,4,5,6,7)], *[f'Knee_HFS_SDE{i}_shared_mask' for i in (100,400,1000)]]:
        moves.append((old/name, dst/'exploratory'/name))
    return old,cm,dst,moves


def lex(p):
    return Path(os.path.abspath(os.fspath(p)))


def relocate(p,moves):
    p=lex(p)
    for s,d in moves:
        try: return d/p.relative_to(s)
        except ValueError: pass
    return p


def links_under(root):
    for folder, dirs, files in os.walk(root, followlinks=False):
        for name in dirs+files:
            p=Path(folder)/name
            if p.is_symlink(): yield p


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--home',type=Path,default=Path('/mnt/SSD2/wsy'))
    p.add_argument('--apply',action='store_true')
    a=p.parse_args();home=lex(a.home);old,cm,dst,moves=plan(home)
    if a.apply:
        # Match Python jobs, not shell commands containing the names in pasted text.
        result=subprocess.run(['ps','-eo','pid=,comm=,args='],capture_output=True,text=True,check=True)
        active=[]
        for line in result.stdout.splitlines():
            parts=line.strip().split(None,2)
            if len(parts)==3 and re.match(r'^(python|pypy|pt_main_thread)',parts[1]) and re.search(r'(?:knee_run|cmred_knee|cmred_dual_protocol|eval_padis\.py|export_knee35_mat\.py)',parts[2]):
                active.append(line)
        if active: raise RuntimeError('Stop/finish active jobs before migration:\n'+'\n'.join(active))
    todo=[]
    for s,d in moves:
        se=os.path.lexists(s);de=os.path.lexists(d)
        if not se and de and d.is_dir() and not d.is_symlink():
            print('ALREADY MOVED:',d);continue
        if not se or de or not s.is_dir() or s.is_symlink():
            raise RuntimeError(f'Unsafe or missing source/destination: {s} -> {d}; source={se}, destination={de}')
        parent=d.parent
        while not parent.exists(): parent=parent.parent
        if s.stat().st_dev!=parent.stat().st_dev:
            raise RuntimeError(f'Cross-filesystem move refused: {s} -> {d}')
        todo.append((s,d));print('MOVE:',s,'\n  ->',d)
    # Strictly check all five formal reconstruction cohorts before moving anything.
    formal_sources=[(moves[i][0]/'R7/evaluate/recons', moves[i][1]/'R7/evaluate/recons') for i in range(3)]
    formal_sources += [(old/'Knee35_HFS_SDE400_shared_mask/HFS_SDE/R7/recons',dst/'HFS-SDE_400_TMI/Shared384/R7/recons'),
                       (cm/'Knee35_CM_Knee/Shared384/R7/recons',dst/'CM-RED_2026_ISBI/Knee35_CM_Knee/Shared384/R7/recons')]
    for s,d in formal_sources:
        root=s if s.is_dir() else d
        missing=[i for i in range(35) if not (root/f'recon_patch_{i}.npy').is_file()]
        if missing: raise RuntimeError(f'Incomplete formal cohort {root}: {missing}')
        print('35/35:',root)
    # Plan link repairs before moving; preserve links to raw data outside moved roots.
    repairs=[]; broken=[]
    for s,d in todo:
        for link in links_under(s):
            raw=os.readlink(link); old_target=lex(link.parent/raw); new_link=relocate(link,moves); new_target=relocate(old_target,moves)
            if not link.exists(): broken.append(str(link))
            new_raw=str(new_target) if os.path.isabs(raw) else os.path.relpath(new_target,new_link.parent)
            if new_raw!=raw: repairs.append((new_link,new_raw))
    if broken: raise RuntimeError('Pre-existing broken links; inspect before moving:\n'+'\n'.join(broken[:30]))
    print(f'Preflight: {len(todo)} directories, {len(repairs)} symlink repairs; Brain untouched.')
    if not a.apply: print('DRY RUN only. Add --apply to move.');return
    # os.rename cannot silently copy across filesystems. Existing destinations forbidden.
    for s,d in todo:
        d.parent.mkdir(parents=True,exist_ok=True)
        if os.path.lexists(d): raise RuntimeError(f'Destination appeared: {d}')
        os.rename(s,d); print('MOVED:',d,flush=True)
    for link,new_raw in repairs:
        tmp=link.with_name(link.name+'.migration_tmp')
        if os.path.lexists(tmp) or not link.is_symlink(): raise RuntimeError(f'Cannot repair {link}')
        tmp.symlink_to(new_raw);os.replace(tmp,link)
    for _,d in formal_sources:
        missing=[i for i in range(35) if not (d/f'recon_patch_{i}.npy').is_file()]
        if missing: raise RuntimeError(f'Post-move missing {d}: {missing}')
    for _,d in moves:
        bad=[str(x) for x in links_under(d) if not x.exists()]
        if bad: raise RuntimeError('Post-move broken links:\n'+'\n'.join(bad[:30]))
    # Remove ONLY empty wrapper directories from old Knee root, no files removed.
    if old.is_dir():
        for folder,_,_ in os.walk(old,topdown=False):
            try: Path(folder).rmdir()
            except OSError: pass
        if old.exists(): print('Unclassified old Knee entries left untouched:',old, list(old.iterdir()))
    for folder in (cm/'data_cache',):
        try: folder.rmdir()
        except OSError: pass
    print('Migration complete. 5 x 35 reconstruction files verified:',dst)
    print('Historical JSON paths retained as provenance; external links outside moved trees were not rewritten.')

if __name__=='__main__': main()
