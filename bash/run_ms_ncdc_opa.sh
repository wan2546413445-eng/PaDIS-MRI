#!/usr/bin/env bash
# MS-NCDC + original identical-patch OPA, lambda=1.25.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-${CUDA_VISIBLE_DEVICES:-2}}
export PYTHONPATH="$PWD/train/padis-mri:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=disabled
unset PADIS_GT_SMOKE PADIS_LSC_PROFILE
base=${RESULT_ROOT:-/mnt/SSD2/wsy/PaDIS-MRI}
runs="$base/PaDIS-MRI-runs/LSC"
data=${DATA_DIR:-/mnt/SSD/wsy/data/fastmri_train_batch0_pilot/brain_train_d384_s200/32dB}
mode=${1:-dry-run}
case "$mode" in
profile|train|resume|dry-run)
    duration=${DURATION_MIMG:-5}
    target=$(python -c 'import sys; print(int(1000*float(sys.argv[1])))' "$duration")
    root="$runs/E2_MS_NCDC_OPA1p25_train_${target}kimg"
    extra=()
    [[ -s "$data/noisy.pt" ]] || { echo "Missing $data/noisy.pt" >&2; exit 1; }
    case "$mode" in
    profile)
        grep -q 'bss_profile = profile_lsc' train/padis-mri/training/training_loop.py
        export PADIS_LSC_PROFILE=1
        root="$runs/E2_MS_NCDC_OPA1p25_profile"
        duration=.002
        ;;
    dry-run) extra+=(--dry-run);;
    resume)
        state=${2:?Supply original training-state-XXXXXX.pt}
        python - "$state" "$target" <<'PY'
import json, re, sys
from pathlib import Path
s=Path(sys.argv[1]); m=re.fullmatch(r'training-state-(\d+)\.pt',s.name)
if not m or not s.is_file() or not s.with_name(f'network-snapshot-{m[1]}.pkl').is_file():
    raise SystemExit('Expected original training state and matching EMA snapshot')
cfg=json.loads((s.parent/'training_options.json').read_text())
n=cfg['network_kwargs']; l=cfg['loss_kwargs']
assert n.get('ms_ncdc'), 'Expected MS-NCDC'
assert n.get('lsc_branches')==3 and n.get('balanced_lsc') and n.get('lsc_scale_shift'), 'Not BSS-LSC'
assert l['class_name']=='training.patch_overlap_independent_loss.IndependentNoiseOverlapPatch_EDMLoss', 'Not original OPA'
assert all(l.get(k)==v for k,v in dict(lambda_overlap=1.25,active_patch_size=64,noise_mode='independent',alignment_mode='symmetric',pair_geometry='identical',spatial_weight_mode='uniform',consistency_weight='uniform').items()), 'Not OPA1.25 configuration'
assert int(m[1])<int(sys.argv[2]), 'Target must exceed checkpoint'
PY
        extra+=(--resume="$state")
        ;;
    esac
    echo "GPU=$CUDA_VISIBLE_DEVICES | MS-NCDC + OPA1.25 | $mode | $root"
    exec torchrun --standalone --nproc_per_node=1 train/padis-mri/train_overlap.py \
        --outdir="$root" --data="$data" \
        --ms-ncdc --lsc-branches=3 --balanced-lsc --lsc-scale-shift \
        --cond=0 --arch=ddpmpp --backbone=songunet --precond=pedm --cbase=128 --cres=2,2,2 \
        --overlap-mode=independent --overlap-geometry=identical \
        --overlap-alignment=symmetric --overlap-spatial-weight=uniform \
        --overlap-consistency-weight=uniform --lambda-overlap=1.25 \
        --batch=4 --batch-gpu=1 --lr=1e-4 --ema=.5 --dropout=.05 --augment=0 --fp16=0 \
        --real_p=.5 --padding=1 --pad_width=64 --patch-list=16,32,64 --patch-probs=.2,.3,.5 \
        --duration="$duration" --tick=10 --snap=50 --dump=50 --workers=4 --seed=123 "${extra[@]}"
    ;;
eval)
    ckpt=${2:?Supply original network-snapshot-XXXXXX.pkl}
    python - "$ckpt" <<'PY'
import json, re, sys
from pathlib import Path
p=Path(sys.argv[1])
assert p.is_file() and re.fullmatch(r'network-snapshot-\d+\.pkl',p.name), 'Use unfused EMA snapshot'
cfg=json.loads((p.parent/'training_options.json').read_text()); n=cfg['network_kwargs']; l=cfg['loss_kwargs']
assert n.get('ms_ncdc'), 'Expected MS-NCDC'
assert n.get('lsc_branches')==3 and n.get('balanced_lsc') and n.get('lsc_scale_shift'), 'Not BSS-LSC'
assert l['class_name']=='training.patch_overlap_independent_loss.IndependentNoiseOverlapPatch_EDMLoss', 'Not original OPA'
assert all(l.get(k)==v for k,v in dict(lambda_overlap=1.25,active_patch_size=64,noise_mode='independent',alignment_mode='symmetric',pair_geometry='identical',spatial_weight_mode='uniform',consistency_weight='uniform').items()), 'Not OPA1.25'
PY
    export VAL_DIR=${VAL_DIR:-/mnt/SSD2/wsy/brain_multicoil/fastmri_3T_eval/val_t2/32dB}
    export PADIS_PATCH_BATCH=${PADIS_PATCH_BATCH:-49} PADIS_PATCH_CHECKPOINT=0
    steps=${DPS_STEPS:-104}; inner=${DPS_INNER:-10}
    digest=$(sha256sum "$ckpt" | cut -d" " -f1)
    export WDR_CHECKPOINT_SHA256="$digest"
    tag=${digest:0:16}
    export SAMPLES=${SAMPLES:-$(seq -s, 0 49)}
    [[ "$steps" =~ ^[1-9][0-9]*$ && "$steps" -ge 2 && "$inner" =~ ^[1-9][0-9]*$ && "$PADIS_PATCH_BATCH" =~ ^[1-9][0-9]*$ ]] || exit 2
    [[ "$SAMPLES" =~ ^[0-9]+(,[0-9]+)*$ ]] || exit 2
    [[ -d "$VAL_DIR" ]] || { echo "Missing T2 directory: $VAL_DIR"; exit 1; }
    subset=$(printf '%s' "$VAL_DIR|$SAMPLES" | sha256sum | cut -c1-12)
    snap=$(basename "$ckpt" .pkl)
    for r in ${MASKS:-4 7 10}; do
        [[ "$r" =~ ^(4|7|10)$ ]] || exit 2
        out="$base/PaDIS-MRI-recon/new_data/LSC/MS_NCDC_OPA1p25_T2_smax10_smin0p003/${snap}_${tag}_pb${PADIS_PATCH_BATCH}/${steps}x${inner}/set_$subset/R$r"
        [[ ! -e "$out" ]] || { echo "Output exists: $out"; exit 1; }
        MODEL_PATH="$ckpt" MODEL_LABEL="MS_NCDC_OPA1p25_$snap" GPU="$CUDA_VISIBLE_DEVICES" PROJECT_DIR="$PWD" \
            WDR_PROFILE=1 MASKS="$r" OUT_ROOT="$out" SAMPLES="$SAMPLES" DPS_STEPS="$steps" DPS_INNER="$inner" \
            bash bash/eval_ms_ncdc_t2.sh
        python tools/lsc_gr_metrics.py "$out" "$VAL_DIR"
    done
    ;;
*) echo 'Modes: dry-run profile train resume eval' >&2; exit 2;;
esac
