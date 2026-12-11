#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/train/padis-mri:$PWD:${PYTHONPATH:-}"
export WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
ROOT=/mnt/SSD2/wsy/PaDIS-MRI/PaDIS-MRI-runs
KIMG=${KIMG:-1000}
NRE_MODE=${NRE_MODE:-all}
NRE_SIGMA_MAX=${NRE_SIGMA_MAX:-0.3}
NRE_CHECKPOINT=${NRE_CHECKPOINT:-$ROOT/NoiseResponse/NRE_C32_P64_F4_Tail20_resume/latest.pt}
DATA_DIR=${DATA_DIR:-/mnt/SSD/wsy/data/fastmri_train_batch0_pilot/brain_train_d384_s200/32dB}
[[ "$KIMG" =~ ^[1-9][0-9]*$ ]] || { echo 'KIMG must be a positive integer' >&2; exit 2; }
args=()
case "$NRE_MODE" in
  all|active|opa) family=OPA; OUT=${OUT:-$ROOT/OPA_NRE}; prefix=C128_OPA1.25 ;;
  e0|e0-all|e0-active) family=E0; OUT=${OUT:-$ROOT/E0_NRE}; prefix=C128_E0 ;;
  *) echo 'Expected opa, all, active, e0, e0-all or e0-active' >&2; exit 2 ;;
esac
if [[ "$family" == E0 ]]; then
  loss_args=(--overlap-mode=single --lambda-overlap=0)
else
  loss_args=(--overlap-mode=independent --overlap-alignment=symmetric --overlap-geometry=identical --overlap-spatial-weight=uniform --lambda-overlap=1.25)
fi
case "$NRE_MODE" in
  all|e0-all) mode=all; name=NRE-All_Tail20_P64 ;;
  active|e0-active) mode=active; name=NRE-Active_smax${NRE_SIGMA_MAX/./p}_Tail20_P64 ;;
  opa|e0) mode=none; name=Baseline ;;
esac
if [[ "$mode" != none ]]; then
  [[ -r "$NRE_CHECKPOINT" ]] || { echo "Missing NRE checkpoint: $NRE_CHECKPOINT" >&2; exit 2; }
  args=(--nre-mode="$mode" --nre-sigma-max="$NRE_SIGMA_MAX" --nre-checkpoint="$NRE_CHECKPOINT")
fi
run="$OUT/${prefix}_${name}_${KIMG}kimg_train"
duration=$(python -c 'import sys; print(int(sys.argv[1])/1000)' "$KIMG")
exec torchrun --standalone --nproc_per_node=1 train/padis-mri/train_overlap.py \
  --outdir="$run" --data="$DATA_DIR" --cond=0 --arch=ddpmpp --precond=pedm \
  --cbase=128 --cres=2,2,2 "${loss_args[@]}" \
  --batch=4 --batch-gpu=1 --lr=1e-4 --ema=0.5 --dropout=0.05 --augment=0 \
  --real_p=0.5 --padding=1 --pad_width=64 --patch-list=16,32,64 --patch-probs=0.2,0.3,0.5 \
  --duration="$duration" --tick=5 --snap=200 --dump=400 --workers=4 --seed=123 "${args[@]}" "$@"
