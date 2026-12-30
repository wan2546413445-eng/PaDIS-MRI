#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${GPU:?Set GPU}" "${DATA_DIR:?Set DATA_DIR}" "${DURATION_MIMG:?Set DURATION_MIMG}" "${OUT_ROOT:?Set OUT_ROOT}"
[[ $GPU =~ ^[0-9]+$ && -s "$DATA_DIR/noisy.pt" ]] || { echo 'Check GPU index and noisy.pt' >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$PWD/train/padis-mri:$PWD${PYTHONPATH:+:$PYTHONPATH}" WANDB_MODE=disabled
unset PADIS_GT_SMOKE PADIS_LSC_PROFILE
data="$DATA_DIR"
duration="$DURATION_MIMG"
root="$OUT_ROOT/CoDiP_SDD_Pair"
extra=(--sdd-pair)
case ${1:-} in
    dry-run) extra+=(--dry-run);;
    train) mkdir -p "$OUT_ROOT"; mkdir "$root";;
    resume) : "${RESUME_STATE:?Specify RESUME_STATE}"; [[ -s "$RESUME_STATE" ]] || exit 2; mkdir -p "$root"; extra+=(--resume="$RESUME_STATE");;
    *) echo 'Specify dry-run, train or resume' >&2; exit 2;;
esac
    exec torchrun --standalone --nproc_per_node=1 train/padis-mri/train_overlap.py \
        --outdir="$root" --data="$data" \
        --lsc-branches=3 --balanced-lsc --lsc-scale-shift \
        --cond=0 --arch=ddpmpp --backbone=songunet --precond=pedm --cbase=128 --cres=2,2,2 \
        --overlap-mode=independent --overlap-geometry=identical \
        --overlap-alignment=symmetric --overlap-spatial-weight=uniform \
        --overlap-consistency-weight=uniform --lambda-overlap=1.25 \
        --batch=4 --batch-gpu=1 --lr=1e-4 --ema=.5 --dropout=.05 --augment=0 --fp16=0 \
        --real_p=.5 --padding=1 --pad_width=64 --patch-list=16,32,64 --patch-probs=.2,.3,.5 \
        --duration="$duration" --tick=10 --snap=50 --dump=50 --workers=4 --seed=123 "${extra[@]}"
