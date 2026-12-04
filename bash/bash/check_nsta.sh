#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONPATH="$PWD/train/padis-mri:$PWD:${PYTHONPATH:-}"
exec python -u tools/check_nsta.py --device cuda --batch 4 --bench "${PADIS_PATCH_BATCH:-49}" "$@"
