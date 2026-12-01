#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export GPU=${GPU:-4}
export TRAIN_ROOT=${TRAIN_ROOT:-/mnt/SSD2/wsy/PaDIS-MRI/PaDIS-MRI-runs/OPA_GT_ENHANCED}
LOG_ROOT="$TRAIN_ROOT/sweep_logs"
lambdas=(1.25)
export PYTHONPATH="$PWD:$PWD/train/padis-mri:${PYTHONPATH:-}"
mkdir -p "$LOG_ROOT"
python tools/test_gt_opa_enhanced.py
# Real training smoke: finite losses/gradients, 16/32/64 coverage, measured memory,
# EMA snapshot reload, as in prior GT-OPA test. Never reuse these weights.
GPU="$GPU" KIMG=1 LAMBDA_OVERLAP="${lambdas[-1]}" bash bash/train_gt_opa_enhanced.sh debug 2>&1 | tee "$LOG_ROOT/smoke_gpu${GPU}.log"
grep -q 'Smoke final EMA snapshot reloaded and verified' "$LOG_ROOT/smoke_gpu${GPU}.log" || { echo 'Smoke verification absent'; exit 1; }
python - "$LOG_ROOT/smoke_gpu${GPU}.log" "${MAX_SMOKE_GIB:-22}" <<'PY_SMOKE'
import sys,re
from pathlib import Path
s=Path(sys.argv[1]).read_text(); peaks=[float(x) for x in re.findall(r'peak_allocated=([0-9.]+) GiB',s)]
assert peaks, 'Missing measured smoke memory'
assert 'covered=[16, 32, 64]' in s, 'Missing full scale coverage'
print(f'Max allocated smoke memory: {max(peaks):.3f} GiB; limit {sys.argv[2]} GiB')
assert max(peaks)<=float(sys.argv[2]), 'Peak exceeds memory budget; stop before long training'
PY_SMOKE
for lam in "${lambdas[@]}"; do
    run="$TRAIN_ROOT/C128_GT-OPA-Enhanced_lam${lam}_1000kimg_train"
    echo "===== GT-OPA-Enhanced lambda=$lam | GPU=$GPU | 1000 kimg ====="
    shopt -s nullglob
    ckpts=("$run"/*/network-snapshot-001000.pkl)
    if (( ${#ckpts[@]} == 0 )); then
        prev=("$run"/*/training_options.json)
        if (( ${#prev[@]} > 0 )); then echo "Incomplete prior run: $run (preserved). Resume separately before restarting queue." >&2; exit 1; fi
        GPU="$GPU" KIMG=1000 LAMBDA_OVERLAP="$lam" bash bash/train_gt_opa_enhanced.sh train 2>&1 | tee "$LOG_ROOT/train_lam${lam}.log"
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
assert l['class_name']=='training.patch_overlap_gt_enhanced_loss.GTEnhancedOverlapPatch_EDMLoss'
assert l['consistency_weight']=='gt_enhanced' and l['lambda_overlap']==float(sys.argv[2]) and l['pair_geometry']=='identical' and l['alignment_mode']=='symmetric' and l['noise_mode']=='independent' and l['active_patch_size']==64
assert c['patch_list']==[16,32,64] and c['patch_probs']==[.2,.3,.5] and c['pad_width']==64
assert not c.get('resume_pkl') and not c.get('resume_state_dump')
print('Verified training configuration',p)
PY
    echo "Training complete: $MODEL"
done
echo "All training completed: $TRAIN_ROOT"
