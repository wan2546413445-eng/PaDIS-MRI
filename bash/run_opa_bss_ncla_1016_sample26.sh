#!/usr/bin/env bash
# OPA-BSS-NCLA 1016-kimg pilot evaluation.
# This wrapper delegates model-specific loading/fusion to the existing
# bash/run_opa_bss_ncla.sh eval entry. It does NOT rewrite DPS internals.
set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-/mnt/SSD/wsy/projects/PaDIS-MRI-main}"
GPU="${GPU:?请显式指定空闲 GPU，例如 GPU=3}"
CKPT="${CKPT:-/mnt/SSD2/wsy/PaDIS-MRI/PaDIS-MRI-runs/OPA_BSS_NCLA/train/00000-aapm_3-uncond-ddpmpp-pedm-gpus1-batch4-fp32-overlap-independent-center-lam1p25-p64-align-symmetric-geom-identical-spatial-uniform/network-snapshot-001016.pkl}"
LAUNCHER="$PROJECT_DIR/bash/run_opa_bss_ncla.sh"

# First pilot: R7 / sample 26. Override MASKS="4 7" only if both masks
# are deliberately requested in this same run.
MASKS="${MASKS:-7}"
SAMPLES="${SAMPLES:-26}"
PADIS_PATCH_BATCH=49
DPS_STEPS=47
DPS_INNER=5

OUT_ROOT="${OUT_ROOT:-/mnt/SSD2/wsy/PaDIS-MRI/PaDIS-MRI-recon/new_data/OPA_BSS_NCLA_1016_smin0p003}"
LOG="$OUT_ROOT/OPA_BSS_NCLA_1016_R7_sample26.log"

[[ -d "$PROJECT_DIR" ]] || { echo "找不到项目目录：$PROJECT_DIR" >&2; exit 2; }
[[ -r "$LAUNCHER" ]] || { echo "找不到 NCLA 评估入口：$LAUNCHER" >&2; exit 2; }
[[ -s "$CKPT" ]] || { echo "找不到或检查点为空：$CKPT" >&2; exit 2; }

for mask in $MASKS; do
    [[ "$mask" == 4 || "$mask" == 7 ]] || { echo "MASKS 仅支持 4 或 7，当前：$mask" >&2; exit 2; }
done
for sample in ${SAMPLES//,/ }; do
    [[ "$sample" =~ ^[0-9]+$ ]] && (( sample <= 31 )) || {
        echo "T1-FLAIR 样本索引必须在 0–31：$sample" >&2; exit 2;
    }
done

mkdir -p "$OUT_ROOT"
export GPU CKPT MASKS SAMPLES OUT_ROOT
export PADIS_PATCH_BATCH DPS_STEPS DPS_INNER
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
unset NOISE_DIR NOISE_COVARIANCE NOISE_COMPLEX_VAR

cat <<EOF
============================================================
OPA-BSS-NCLA 1016-kimg pilot
GPU                 : $GPU
Checkpoint          : $CKPT
Dataset             : T1-FLAIR
Masks               : $MASKS
Samples             : $SAMPLES
Posterior            : Pure DPS
Noise levels         : $DPS_STEPS
Inner loops          : $DPS_INNER
Total updates        : $((DPS_STEPS * DPS_INNER))
Sigma max -> min     : 1.0 -> 0.003
Rho / Zeta           : 7 / 3
Seed                 : 123
PADIS_PATCH_BATCH    : $PADIS_PATCH_BATCH
Output root          : $OUT_ROOT
============================================================
EOF

cd "$PROJECT_DIR"

# Keep NCLA's own eval path responsible for its model-specific loading /
# fusion. The fixed DPS controls are passed through the established env
# interface consumed by the paired sigma-1 evaluation core.
set -o pipefail
GPU="$GPU" \
MASKS="$MASKS" \
SAMPLES="$SAMPLES" \
OUT_ROOT="$OUT_ROOT" \
PADIS_PATCH_BATCH="$PADIS_PATCH_BATCH" \
DPS_STEPS="$DPS_STEPS" \
DPS_INNER="$DPS_INNER" \
bash "$LAUNCHER" eval "$CKPT" 2>&1 | tee "$LOG"

echo
echo "评估进程已结束。现在核验结果中的实际配置……"
python "$(dirname "$0")/verify_opa_bss_ncla_eval.py" \
    --root "$OUT_ROOT" --samples "$SAMPLES" --masks "$MASKS"
