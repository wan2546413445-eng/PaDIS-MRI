#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONPATH="$PWD/train/padis-mri:$PWD/eval:$PWD:${PYTHONPATH:-}" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export PADIS_PATCH_BATCH=${PADIS_PATCH_BATCH:-49} PADIS_PATCH_CHECKPOINT=0
: "${MODEL_PATH:?Set MODEL_PATH to a fused EMA snapshot}"
: "${OUT_DIR:?Set OUT_DIR to a fresh result directory}"
VAL_DIR=${VAL_DIR:-/mnt/SSD2/wsy/brain_multicoil/fastmri_3T_eval/val_t1-flair_subsamp/32dB}
MASK=${MASK:-7}
IFS=, read -ra indices <<< "${SAMPLES:-26}"
mkdir -p "$OUT_DIR"
for idx in "${indices[@]}"; do
  out="$OUT_DIR/sample_$idx"
  python -u tools/run_nsta_eval.py --model "$MODEL_PATH" --out "$out" --mask "$MASK" --samples "$idx" --val-dir "$VAL_DIR" "$@"
  ev="$out/evaluate"
  if [[ -f tools/lsc_gr_support/post_eval_espirit.py ]]; then
    python tools/lsc_gr_support/post_eval_espirit.py --recon-dir "$ev/recons" --val-dir "$VAL_DIR" --mask-select "$MASK" --plot-dir "$ev/comp_plots_espirit"
  else
    echo 'Existing project ESPIRiT post-eval script is missing; not replacing it' >&2
  fi
done
if [[ -f tools/lsc_gr_metrics.py ]]; then
  python tools/lsc_gr_metrics.py "$OUT_DIR" "$VAL_DIR"
else
  echo 'Existing foreground metric script tools/lsc_gr_metrics.py missing; foreground metrics not computed' >&2
fi
