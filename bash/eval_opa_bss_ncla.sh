#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PROJECT_DIR="$PWD" CUDA_VISIBLE_DEVICES=${GPU:-0}
export GPU="$CUDA_VISIBLE_DEVICES" PYTHONPATH="$PWD:$PWD/train/padis-mri:$PWD/eval:${PYTHONPATH:-}"
export PADIS_PATCH_BATCH=${PADIS_PATCH_BATCH:-49} PADIS_PATCH_CHECKPOINT=0
export VAL_DIR=${VAL_DIR:-/mnt/SSD2/wsy/brain_multicoil/fastmri_3T_eval/val_t1-flair_subsamp/32dB}
method=${1:?dps or pula}
export MODEL_PATH=${2:?EMA snapshot} SAMPLES=${SAMPLES:-26}
tag=$(sha256sum "$MODEL_PATH" | cut -c1-16)
for mask in ${MASKS:-4 7}; do
    group="${RESULT_ROOT:-/mnt/SSD2/wsy/PaDIS-MRI}/PaDIS-MRI-recon/new_data/OPA_BSS_NCLA/$tag/$method/pb${PADIS_PATCH_BATCH}/R$mask"
    case "$method" in
    dps)
        OUT_ROOT="$group" MASKS="$mask" DPS_STEPS=40 DPS_INNER=6 WDR_PROFILE=1 MODEL_LABEL="$(basename "$MODEL_PATH")" bash bash/eval_ncla_dps.sh ;;
    pula)
        python tools/ncla_replay_pula.py "${PULA_CONFIG:?Set PULA_CONFIG to an original OPA 47x5 evaluate/config.json}" "$mask" "$group"
        grid=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["grid_mode"])' "$PULA_CONFIG")
        group="$group/$grid" ;;
    *) exit 2 ;;
    esac
    IFS=, read -ra indices <<< "$SAMPLES"
    for i in "${indices[@]}"; do
        ev="$group/sample_$i/evaluate"
        python tools/lsc_gr_support/post_eval_espirit.py --recon-dir "$ev/recons" --val-dir "$VAL_DIR" \
            --mask-select "$mask" --plot-dir "$ev/comp_plots_espirit"
    done
    if [[ $method == dps ]]; then python tools/lsc_gr_metrics.py "$group" "$VAL_DIR"; fi
done
