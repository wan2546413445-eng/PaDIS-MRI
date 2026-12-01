#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export GPU=${GPU:-4}
export TRAIN_ROOT=${TRAIN_ROOT:-/mnt/SSD2/wsy/PaDIS-MRI/PaDIS-MRI-runs/OPA_GT_ENHANCED}
EVAL_ROOT=${EVAL_ROOT:-/mnt/SSD2/wsy/PaDIS-MRI/PaDIS-MRI-recon/new_data/GT_OPA_Enhanced_1000k}
lambdas=(1.25)
export PYTHONPATH="$PWD:$PWD/train/padis-mri:$PWD/eval:${PYTHONPATH:-}"
mkdir -p "$EVAL_ROOT"
for f in eval_fast/run.py eval/post_eval_espirit.py tools/gt_opa_enhanced_reference_N4.csv; do [[ -r "$f" ]] || { echo "Missing $f" >&2; exit 1; }; done
for i in 4 8 22 26; do [[ -r /mnt/SSD2/wsy/brain_multicoil/fastmri_3T_eval/val_t1-flair_subsamp/32dB/sample_$i.pt ]] || { echo "Missing validation sample $i" >&2; exit 1; }; done
# Evaluation only: preflight all existing checkpoints before starting inference.
shopt -s nullglob
models=()
for lam in "${lambdas[@]}"; do
    run="$TRAIN_ROOT/C128_GT-OPA-Enhanced_lam${lam}_1000kimg_train"
    echo "===== Verify GT-OPA-Enhanced lambda=$lam | 1000 kimg ====="
    shopt -s nullglob
    ckpts=("$run"/*/network-snapshot-001000.pkl)
    (( ${#ckpts[@]} == 1 )) || { echo "Expected unique 1000k snapshot in $run, found ${#ckpts[@]}" >&2; exit 1; }
    MODEL=${ckpts[0]}
    [[ -s "$MODEL" ]] || { echo "Missing final snapshot: $MODEL"; exit 1; }
    python - "$MODEL" "$lam" <<'PY'
import sys,json
from pathlib import Path
p=Path(sys.argv[1]); c=json.loads((p.parent/'training_options.json').read_text()); l=c['loss_kwargs']; n=c['network_kwargs']
assert c['total_kimg']==1000 and c['seed']==123 and c['batch_size']==4 and c['batch_gpu']==1 and c['ema_halflife_kimg']==500
assert n['model_channels']==128 and n['channel_mult']==[2,2,2] and n['dropout']==.05
assert l['class_name']=='training.patch_overlap_gt_enhanced_loss.GTEnhancedOverlapPatch_EDMLoss'
assert l['consistency_weight']=='gt_enhanced' and l['lambda_overlap']==float(sys.argv[2]) and l['pair_geometry']=='identical' and l['alignment_mode']=='symmetric' and l['noise_mode']=='independent' and l['active_patch_size']==64
assert c['patch_list']==[16,32,64] and c['patch_probs']==[.2,.3,.5] and c['pad_width']==64
assert not c.get('resume_pkl') and not c.get('resume_state_dump')
print('Verified training configuration',p)
PY
    models+=("$MODEL")
done
for idx in "${!lambdas[@]}"; do
    lam=${lambdas[$idx]}
    MODEL=${models[$idx]}
    echo "===== Evaluation only | lambda=$lam | GPU=$GPU ====="
    python -u tools/eval_gt_opa_enhanced.py --model "$MODEL" --lambda "$lam" --output "$EVAL_ROOT/lam${lam}" --gpu "$GPU" 2>&1 | tee "$EVAL_ROOT/eval_lam${lam}.log"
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
