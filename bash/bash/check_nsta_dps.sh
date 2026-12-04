#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONPATH="$PWD/train/padis-mri:$PWD/eval:$PWD:${PYTHONPATH:-}"
export PADIS_PATCH_BATCH=${PADIS_PATCH_BATCH:-49} PADIS_PATCH_CHECKPOINT=0 MPLBACKEND=Agg
exec python -u tools/nsta_dps_step.py "$@"
