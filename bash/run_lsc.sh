#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?use profile, train, fuse or eval}
variant=${2:?use 0, 3, 4 or 5}
case "$variant" in 0) label=E0_Baseline ;; 3|4|5) label=E0_LSC$variant ;; *) exit 2 ;; esac
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?set a GPU index}
export PYTHONPATH="$PWD/train/padis-mri:$PWD${PYTHONPATH:+:$PYTHONPATH}" WANDB_MODE=disabled
base=${RESULT_ROOT:-/mnt/SSD2/wsy/PaDIS-MRI}
runs="$base/PaDIS-MRI-runs/LSC"
case "$mode" in
check)
    exec python tools/check_lsc.py --device cuda --variant "$variant"
    ;;
profile|train)
    if [[ $mode == profile ]]; then export PADIS_LSC_PROFILE=1; else unset PADIS_LSC_PROFILE; fi
    exec torchrun --standalone --nproc_per_node=1 train/padis-mri/train_agg_simplified.py \
        --outdir="$runs/${label}_${mode}_1000kimg" \
        --data="${DATA_DIR:-/mnt/SSD/wsy/data/fastmri_train_batch0_pilot/brain_train_d384_s200/32dB}" \
        --lsc-branches="$variant" --agg-rho=0 --agg-gamma=0 --cond=0 --arch=ddpmpp \
        --precond=pedm --cbase=128 --cres=2,2,2 --batch=4 --batch-gpu=1 \
        --lr=1e-4 --ema=0.5 --dropout=0.05 --augment=0 --real_p=0.5 --padding=1 --pad_width=64 \
        --patch-list=16,32,64 --patch-probs=0.2,0.3,0.5 --duration=1 --tick=10 --snap=50 --dump=50 --workers=4 --seed=123
    ;;
fuse|eval|step|bench|verify)
    src=${3:-}
    if [[ -z $src ]]; then
        # Select only a completed 1000-kimg run. Require an explicit filename if ambiguous.
        shopt -s nullglob
        matches=("$runs/${label}_train_1000kimg"/*/network-snapshot-001000.pkl)
        if [[ ${#matches[@]} != 1 ]]; then
            echo "Supply the actual snapshot as argument 3 (found ${#matches[@]} matches)." >&2
            exit 2
        fi
        src=${matches[0]}
        if [[ ( $mode == eval || $mode == step || $mode == bench ) && $variant != 0 ]]; then src=${src%.pkl}-fused.pkl; fi
    fi
    [[ -f $src ]] || { echo "Missing snapshot: $src" >&2; exit 1; }
    if [[ $mode == fuse ]]; then
        exec python tools/fuse_lsc.py "$src" "${src%.pkl}-fused.pkl"
    fi
    if [[ $mode == verify ]]; then
        python tools/check_lsc.py --device cuda --snapshot "$src"
        PYTHONPATH="$PWD/eval:$PYTHONPATH" python tools/lsc_dps_step.py "$src" --compare "${src%.pkl}-fused.pkl"
        exit
    fi
    if [[ $variant != 0 && $src != *-fused.pkl ]]; then echo 'Expected a fused snapshot' >&2; exit 2; fi
    if [[ $mode == step ]]; then
        PYTHONPATH="$PWD/eval:$PYTHONPATH" exec python tools/lsc_dps_step.py "$src"
    fi
    if [[ $mode == bench ]]; then
        exec python tools/check_lsc.py --device cuda --snapshot "$src" --benchmark-batch "${PADIS_PATCH_BATCH:-49}"
    fi
    tag=$(sha256sum "$src" | cut -c1-16)
    for mask in 4 7; do
        PROJECT_DIR="$PWD" GPU="$CUDA_VISIBLE_DEVICES" MODEL_PATH="$src" MODEL_LABEL="$label" \
        OUT_ROOT="$base/PaDIS-MRI-recon/new_data/LSC/${label}_${tag}/T1FLAIR_R${mask}_pb${PADIS_PATCH_BATCH:-49}" \
        WDR_PROFILE=1 MASKS="$mask" DPS_STEPS=40 DPS_INNER=6 bash bash/eval_paired_sigma1_core.sh
    done
    ;;
*) exit 2 ;;
esac
