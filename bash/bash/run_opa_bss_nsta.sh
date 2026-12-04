#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONPATH="$PWD/train/padis-mri:$PWD:${PYTHONPATH:-}" WANDB_MODE=disabled
unset PADIS_GT_SMOKE PADIS_LSC_PROFILE NCLA_PROFILE_BASELINE
mode=${1:-smoke}; shift || true
case "$mode" in
 smoke) export PADIS_LSC_PROFILE=1; enabled=true ;;
 baseline-smoke) export PADIS_LSC_PROFILE=1; enabled=false ;;
 train) enabled=true ;;
 *) echo 'Usage: smoke|baseline-smoke|train [--resume=...]' >&2; exit 2;;
esac
root=${RESULT_ROOT:-/mnt/SSD2/wsy/PaDIS-MRI}/PaDIS-MRI-runs/OPA_BSS_NSTA/$mode
data=${DATA_DIR:-/mnt/SSD/wsy/data/fastmri_train_batch0_pilot/brain_train_d384_s200/32dB}
exec torchrun --standalone --nproc_per_node=1 train/padis-mri/train_opa_bss_nsta.py \
 --nsta="$enabled" --outdir="$root" --data="$data" --cond=0 --arch=ddpmpp --precond=pedm --cbase=128 --cres=2,2,2 \
 --overlap-mode=independent --overlap-alignment=symmetric --overlap-geometry=identical \
 --overlap-spatial-weight=uniform --lambda-overlap=1.25 --batch=4 --batch-gpu=1 \
 --lr=.0001 --ema=.5 --dropout=.05 --augment=0 --fp16=0 --real_p=.5 --padding=1 --pad_width=64 \
 --patch-list=16,32,64 --patch-probs=.2,.3,.5 --duration="${DURATION:-1}" --tick=5 --snap=100 --dump=100 --workers=4 --seed=123 "$@"
