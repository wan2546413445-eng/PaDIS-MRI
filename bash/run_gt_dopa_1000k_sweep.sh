#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export GPU=${GPU:-4}
export TRAIN_ROOT=${TRAIN_ROOT:-/mnt/SSD2/wsy/PaDIS-MRI/PaDIS-MRI-runs/OPA_GT_DOPA}
EVAL_ROOT=${EVAL_ROOT:-/mnt/SSD2/wsy/PaDIS-MRI/PaDIS-MRI-recon/new_data/GT_DOPA_1000k}
read -ra lambdas <<< "${LAMBDAS:-1.0 1.25 1.5 1.75 2.0}"
export PYTHONPATH="$PWD:$PWD/train/padis-mri:$PWD/eval:${PYTHONPATH:-}"
mkdir -p "$EVAL_ROOT"
for f in eval_fast/run.py eval/post_eval_espirit.py tools/gt_dopa_reference_1000k.csv; do [[ -r "$f" ]] || { echo "Missing $f" >&2; exit 1; }; done
for i in 0 4 8 13 18 22 26 31; do [[ -r /mnt/SSD2/wsy/brain_multicoil/fastmri_3T_eval/val_t1-flair_subsamp/32dB/sample_$i.pt ]] || { echo "Missing validation sample $i" >&2; exit 1; }; done
python tools/test_gt_dopa.py
# Real training smoke: finite losses/gradients, 16/32/64 coverage, measured memory,
# EMA snapshot reload, as in prior GT-OPA test. Never reuse these weights.
GPU="$GPU" KIMG=1 LAMBDA_OVERLAP="${lambdas[-1]}" bash bash/train_gt_dopa.sh debug 2>&1 | tee "$EVAL_ROOT/smoke_gpu${GPU}.log"
grep -q 'Smoke final EMA snapshot reloaded and verified' "$EVAL_ROOT/smoke_gpu${GPU}.log" || { echo 'Smoke verification absent'; exit 1; }
python - "$EVAL_ROOT/smoke_gpu${GPU}.log" "${MAX_SMOKE_GIB:-22}" <<'PY_SMOKE'
import sys,re
from pathlib import Path
s=Path(sys.argv[1]).read_text(); peaks=[float(x) for x in re.findall(r'peak_allocated=([0-9.]+) GiB',s)]
assert peaks, 'Missing measured smoke memory'
assert 'covered=[16, 32, 64]' in s, 'Missing full scale coverage'
print(f'Max allocated smoke memory: {max(peaks):.3f} GiB; limit {sys.argv[2]} GiB')
assert max(peaks)<=float(sys.argv[2]), 'Peak exceeds memory budget; stop before long training'
PY_SMOKE
for lam in "${lambdas[@]}"; do
    run="$TRAIN_ROOT/C128_GT-DOPA_lam${lam}_1000kimg_train"
    echo "===== GT-DOPA lambda=$lam | GPU=$GPU | 1000 kimg ====="
    shopt -s nullglob
    ckpts=("$run"/*/network-snapshot-001000.pkl)
    if (( ${#ckpts[@]} == 0 )); then
        prev=("$run"/*/training_options.json)
        if (( ${#prev[@]} > 0 )); then echo "Incomplete prior run: $run (preserved). Resume separately before restarting queue." >&2; exit 1; fi
        GPU="$GPU" KIMG=1000 LAMBDA_OVERLAP="$lam" bash bash/train_gt_dopa.sh train 2>&1 | tee "$EVAL_ROOT/train_lam${lam}.log"
        ckpts=("$run"/*/network-snapshot-001000.pkl)
    fi
    (( ${#ckpts[@]} == 1 )) || { echo "Expected unique 1000k snapshot in $run, found ${#ckpts[@]}" >&2; exit 1; }
    MODEL=${ckpts[0]}
    [[ -s "$MODEL" && -s "${MODEL%/*}/training-state-001000.pt" ]] || { echo 'Missing final snapshot/state'; exit 1; }
    python - "$MODEL" "$lam" <<'PY'
import sys,json
from pathlib import Path
p=Path(sys.argv[1]); c=json.loads((p.parent/'training_options.json').read_text()); l=c['loss_kwargs']; n=c['network_kwargs']
assert c['total_kimg']==1000 and c['seed']==123 and c['batch_size']==4 and c['batch_gpu']==1 and c['ema_halflife_kimg']==500
assert n['model_channels']==128 and n['channel_mult']==[2,2,2] and n['dropout']==.05
assert l['class_name']=='training.patch_overlap_gt_directional_loss.GTDirectionalOverlapPatch_EDMLoss'
assert l['consistency_weight']=='gt_directional' and l['lambda_overlap']==float(sys.argv[2]) and l['pair_geometry']=='identical' and l['alignment_mode']=='symmetric' and l['noise_mode']=='independent' and l['active_patch_size']==64
assert c['patch_list']==[16,32,64] and c['patch_probs']==[.2,.3,.5] and c['pad_width']==64
assert not c.get('resume_pkl') and not c.get('resume_state_dump')
print('Verified training configuration',p)
PY
    python -u tools/eval_gt_dopa.py --model "$MODEL" --lambda "$lam" --output "$EVAL_ROOT/lam${lam}" --gpu "$GPU"
    # Rebuild combined CSV after every finished coefficient. No missing group silently treated as zero.
    python - "$EVAL_ROOT" <<'PY'
import sys,csv
from pathlib import Path
r=Path(sys.argv[1])
for name,dest in [('summary.csv','summary_all_lambdas.csv'),('paired_vs_baseline.csv','paired_all_lambdas.csv'),('per_image.csv','all_per_image.csv')]:
    rows=[]
    for p in sorted(r.glob('lam*/'+name)):
        with p.open() as f: rows+=list(csv.DictReader(f))
    if rows:
        rows.sort(key=lambda x:(float(x['lambda_overlap']),int(x['R'])))
        with (r/dest).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('Combined results:',r/'summary_all_lambdas.csv')
PY
done
echo "Completed: $EVAL_ROOT"
