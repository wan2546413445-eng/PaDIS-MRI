#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-${CUDA_VISIBLE_DEVICES:-2}}
export PYTHONPATH="$PWD/train/padis-mri:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=disabled PADIS_PATCH_BATCH=${PADIS_PATCH_BATCH:-49} PADIS_PATCH_CHECKPOINT=0
unset PADIS_GT_SMOKE PADIS_LSC_PROFILE
mode=${1:-check}
base=${RESULT_ROOT:-/mnt/SSD2/wsy/PaDIS-MRI}
runs="$base/PaDIS-MRI-runs/LSC"
root="$runs/E0_LSC_GR_train_1000kimg"
entry=train/padis-mri/train_agg_simplified.py
case "$mode" in
check) exec python tools/check_lsc_gr.py --device cuda ;;
train|profile|resume)
    data=${DATA_DIR:-/mnt/SSD/wsy/data/fastmri_train_batch0_pilot/brain_train_d384_s200/32dB}
    [[ -s "$data/noisy.pt" ]] || { echo "Missing $data/noisy.pt" >&2; exit 1; }
    extra=()
    duration=1
    if [[ $mode == profile ]]; then
        export PADIS_LSC_PROFILE=1
        root="$runs/E0_LSC_GR_profile"
        # Also bound the duration if installed in a project missing the profiling hook.
        duration=.002
        grep -q 'if profile_lsc:' train/padis-mri/training/training_loop.py
    elif [[ $mode == resume ]]; then
        state=${2:?supply actual training-state-XXXXXX.pt}
        duration=${DURATION_MIMG:-1}
        python - "$state" "$duration" <<'PY'
from pathlib import Path
import json, re, sys
s = Path(sys.argv[1])
m = re.fullmatch(r'training-state-(\d+)\.pt', s.name)
if not m or not s.is_file() or not s.with_name(f'network-snapshot-{m[1]}.pkl').is_file():
    raise SystemExit('Expected an original training state and matching EMA snapshot')
cfg = json.loads((s.parent/'training_options.json').read_text())
if not cfg['network_kwargs'].get('lsc_gr') or int(m[1]) >= 1000 * float(sys.argv[2]):
    raise SystemExit('Expected GR state below target duration')
PY
        target=$(python -c 'import sys; print(int(1000*float(sys.argv[1])))' "$duration")
        root="$runs/E0_LSC_GR_train_${target}kimg"
        extra+=(--resume="$state")
    fi
    echo "GPU=$CUDA_VISIBLE_DEVICES output=$root"
    exec torchrun --standalone --nproc_per_node=1 "$entry" --lsc-gr --desc=lsc-gr \
        --outdir="$root" --data="$data" --cond=0 --arch=ddpmpp --precond=pedm --cbase=128 --cres=2,2,2 \
        --agg-rho=0 --agg-gamma=0 --agg-score-mode=multiply --batch=4 --batch-gpu=1 --lr=1e-4 --ema=.5 \
        --dropout=.05 --augment=0 --fp16=0 --real_p=.5 --padding=1 --pad_width=64 \
        --patch-list=16,32,64 --patch-probs=.2,.3,.5 --duration="$duration" --tick=10 --snap=50 --dump=50 \
        --workers=4 --seed=123 "${extra[@]}"
    ;;
fuse|verify|step|eval) ;;
*) echo 'Modes: check profile train resume fuse verify step eval' >&2; exit 2 ;;
esac
src=$(python - "$root" "${2:-}" <<'PY'
from pathlib import Path
import json, re, sys
root = Path(sys.argv[1])
if sys.argv[2]:
    path = Path(sys.argv[2])
else:
    dirs = sorted(p.parent for p in root.glob('*/training_options.json'))
    if len(dirs) != 1:
        raise SystemExit(f'Found {len(dirs)} runs under {root}. Supply the actual EMA snapshot as argument 2.')
    paths = [p for p in dirs[0].glob('network-snapshot-*.pkl')
             if re.fullmatch(r'network-snapshot-\d+\.pkl',p.name) and abs(int(p.stem.split('-')[-1])-1000) <= 20]
    if not paths:
        raise SystemExit('No EMA near 1000 kimg; pass the actual snapshot as argument 2.')
    path = min(paths,key=lambda p:(abs(int(p.stem.split('-')[-1])-1000),p.name))
if not path.is_file() or not re.fullmatch(r'network-snapshot-\d+\.pkl',path.name):
    raise SystemExit(f'Expected an unfused EMA snapshot: {path}')
cfg = json.loads((path.parent/'training_options.json').read_text())
if not cfg['network_kwargs'].get('lsc_gr'):
    raise SystemExit(f'Expected LSC-GR: {path}')
print(path.resolve())
PY
)
fused="${src%.pkl}-fused.pkl"
echo "Selected EMA: $src"
if [[ $mode == fuse ]]; then exec python tools/fuse_lsc_gr.py "$src" "$fused"; fi
[[ -s "$fused" ]] || { echo "Run fuse first: $fused" >&2; exit 1; }
if [[ $mode == verify ]]; then
    python tools/check_lsc_gr.py --device cuda --compare "$src" "$fused"
    PYTHONPATH="$PWD/eval:$PYTHONPATH" exec python tools/lsc_dps_step.py "$src" --compare "$fused" --steps 47
fi
if [[ $mode == step ]]; then
    PYTHONPATH="$PWD/eval:$PYTHONPATH" exec python tools/lsc_dps_step.py "$fused" --steps 47
fi
[[ -s eval/post_eval_espirit.py ]] || { echo 'Missing ESPIRiT evaluator. Restore the archived project version with: cp -n tools/lsc_gr_support/post_eval_espirit.py eval/post_eval_espirit.py' >&2; exit 1; }
tag=$(sha256sum "$fused" | cut -c1-16)
snap=$(basename "$src" .pkl)
export VAL_DIR=${VAL_DIR:-/mnt/SSD2/wsy/brain_multicoil/fastmri_3T_eval/val_t1-flair_subsamp/32dB}
for mask in ${MASKS:-4 7}; do
    out="$base/PaDIS-MRI-recon/new_data/LSC/LSC_GR_1000k_smin0p003/${snap}_${tag}_pb${PADIS_PATCH_BATCH}/R$mask"
    MODEL_PATH="$fused" MODEL_LABEL="E0_LSC_GR_$snap" GPU="$CUDA_VISIBLE_DEVICES" PROJECT_DIR="$PWD" \
        WDR_PROFILE=1 MASKS="$mask" OUT_ROOT="$out" SAMPLES="${SAMPLES:-26}" DPS_STEPS=47 DPS_INNER=5 \
        bash bash/eval_paired_sigma1_core.sh
    python tools/lsc_gr_metrics.py "$out" "$VAL_DIR"
done
