#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-train}
GPU=${GPU:-${CUDA_VISIBLE_DEVICES:-2}}
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$PWD/train/padis-mri:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export PADIS_PATCH_BATCH=${PADIS_PATCH_BATCH:-49}
unset PADIS_GT_SMOKE PADIS_LSC_PROFILE
base=${RESULT_ROOT:-/mnt/SSD2/wsy/PaDIS-MRI}
runs="$base/PaDIS-MRI-runs/LSC"
label=E0_LSC3_CGA
train_root="$runs/${label}_train_1000kimg"
profile_root="$runs/${label}_profile_1000kimg"
data=${DATA_DIR:-/mnt/SSD/wsy/data/fastmri_train_batch0_pilot/brain_train_d384_s200/32dB}

train_args=(
    --data="$data"
    --lsc-branches=3 --decoder-cga --agg-score-mode=multiply --agg-rho=0 --agg-gamma=0 --cond=0 --arch=ddpmpp
    --precond=pedm --cbase=128 --cres=2,2,2 --batch=4 --batch-gpu=1
    --lr=1e-4 --ema=0.5 --dropout=0.05 --augment=0 --real_p=0.5 --padding=1 --pad_width=64
    --patch-list=16,32,64 --patch-probs=0.2,0.3,0.5
    --duration=1 --tick=10 --snap=50 --dump=50 --workers=4 --seed=123
    --desc=lsc3-cga
)

case "$mode" in
pa-bench)
    exec python tools/check_lsc3_cga.py --device cuda --pa-bench
    ;;
check)
    exec python tools/check_lsc3_cga.py --device cuda
    ;;
profile)
    # Existing real-data training-loop profiler exits after >=6 optimizer updates
    # with all three sizes covered after warmup. A short run, no new training recipe.
    [[ -s "$data/noisy.pt" ]] || { echo "Missing dataset: $data/noisy.pt" >&2; exit 1; }
    grep -q 'PADIS_LSC_PROFILE' train/padis-mri/training/training_loop.py || { echo 'Missing existing LSC profiler; refusing to start a long profile run' >&2; exit 1; }
    export PADIS_LSC_PROFILE=1
    exec torchrun --standalone --nproc_per_node=1 train/padis-mri/train_agg_simplified.py --outdir="$profile_root" "${train_args[@]}"
    ;;
train)
    [[ -s "$data/noisy.pt" ]] || { echo "Missing dataset: $data/noisy.pt" >&2; exit 1; }
    exec torchrun --standalone --nproc_per_node=1 train/padis-mri/train_agg_simplified.py --outdir="$train_root" "${train_args[@]}"
    ;;
fuse|verify|eval|step)
    src=${2:-}
    if [[ -z "$src" ]]; then
        shopt -s nullglob
        matches=("$train_root"/*/network-snapshot-001000.pkl)
        if [[ ${#matches[@]} != 1 ]]; then
            echo "Supply the unfused 1000-kimg checkpoint as argument 2 (found ${#matches[@]} matches)." >&2
            exit 2
        fi
        src=${matches[0]}
    fi
    [[ -s "$src" && "$src" != *-fused.pkl ]] || { echo "Expected an unfused checkpoint: $src" >&2; exit 1; }
    # Guard against accidentally using old LSC or OPA weights.
    python - "$src" <<'PY_META'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
c = json.loads((p.parent / 'training_options.json').read_text())
n = c['network_kwargs']; l = c['loss_kwargs']
assert n.get('lsc_branches') == 3 and n.get('decoder_cga') is True, n
assert n.get('model_channels') == 128 and n.get('channel_mult') == [2, 2, 2], n
assert l['class_name'].endswith('SimplifiedAggPatchEDMLoss'), l
assert float(l['agg_rho']) == 0 and float(l['agg_gamma']) == 0, l
assert c['seed'] == 123 and c['total_kimg'] == 1000, c
assert p.name == 'network-snapshot-001000.pkl', p
print('Verified E0-LSC3-CGA 1000 kimg:', p)
PY_META
    fused="${src%.pkl}-fused.pkl"
    if [[ "$mode" == fuse ]]; then
        exec python tools/fuse_lsc.py "$src" "$fused"
    fi
    [[ -s "$fused" ]] || { echo "Fuse first: $fused" >&2; exit 1; }
    if [[ "$mode" == verify ]]; then
        python tools/check_lsc.py --device cuda --snapshot "$src"
        PYTHONPATH="$PWD/eval:$PYTHONPATH" exec python tools/lsc_dps_step.py "$src" --compare "$fused"
    fi
    if [[ "$mode" == step ]]; then
        PYTHONPATH="$PWD/eval:$PYTHONPATH" exec python tools/lsc_dps_step.py "$fused"
    fi
    # Reuse exactly the same DPS runner and sigma-min override as LSC3.
    # Do not alter the original file on disk.
    tag=$(sha256sum "$fused" | cut -c1-16)
    core=bash/eval_paired_sigma1_core.sh
    [[ -s "$core" ]] || { echo "Missing $core" >&2; exit 1; }
    grep -q '\.003' "$core" || { echo 'Expected original .003 schedule in DPS runner; inspect current script before eval' >&2; exit 1; }
    for r in ${MASKS:-4 7}; do
        [[ "$r" == 4 || "$r" == 7 ]] || exit 2
        PROJECT_DIR="$PWD" GPU="$GPU" MODEL_PATH="$fused" MODEL_LABEL="${label}_C128_1000k" \
        OUT_ROOT="$base/PaDIS-MRI-recon/new_data/LSC/LSC3_CGA_1000k_${tag}_47x5_smin0p01_pb${PADIS_PATCH_BATCH}/R${r}" \
        WDR_PROFILE=1 MASKS="$r" SAMPLES="${SAMPLES:-0,4,8,13,18,22,26,31}" \
        DPS_STEPS=47 DPS_INNER=5 bash <(sed 's/\.003/.01/g' "$core")
    done
    ;;
*) echo 'Usage: GPU=2 bash bash/run_lsc3_cga.sh {check|pa-bench|profile|train|fuse|verify|step|eval} [unfused_checkpoint]' >&2; exit 2 ;;
esac
