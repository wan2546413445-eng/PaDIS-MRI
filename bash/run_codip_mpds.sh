#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export PYTHONPATH="$PWD/train/padis-mri:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=disabled
unset PADIS_GT_SMOKE PADIS_LSC_PROFILE
root="${RESULT_ROOT:-/mnt/SSD2/wsy/PaDIS-MRI}/PaDIS-MRI-runs/CoDiP_MPDS"
data=${DATA_DIR:-/mnt/SSD/wsy/data/fastmri_train_batch0_pilot/brain_train_d384_s200/32dB}
mode=${1:-dry-run}
duration=${DURATION_MIMG:-5}
extra=()
runner=(torchrun --standalone --nproc_per_node=1)
usage() { echo "Usage: $0 [dry-run|train|resume training-state-XXXXXX.pt]" >&2; exit 2; }
case "$mode" in
    dry-run) (( $# <= 1 )) || usage; runner=(python); extra+=(--dry-run) ;;
    train) (( $# == 1 )) || usage ;;
    resume) (( $# == 2 )) || usage
        duration=${DURATION_MIMG:-5}
        extra+=(--resume="$2") ;;
    *) usage ;;
esac
if [[ "$mode" != dry-run && ! -s "$data/noisy.pt" ]]; then
    echo "Missing $data/noisy.pt" >&2
    exit 1
fi
echo "GPU=$CUDA_VISIBLE_DEVICES mode=$mode"
exec "${runner[@]}" train/padis-mri/train_mpds.py \
    --mpds-beta="${MPDS_BETA:-0.5}" \
    --outdir="$root" --data="$data" --duration="$duration" "${extra[@]}"
