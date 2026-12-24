#!/usr/bin/env bash
set -euo pipefail
cd "${PROJECT_DIR:-/mnt/SSD/wsy/projects/PaDIS-MRI-main}"
export PYTHONPATH="$PWD:$PWD/eval:$PWD/train/padis-mri${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
export BART_TOOLBOX="${BART_TOOLBOX:-/mnt/SSD/wsy/bart}"
export OPENBLAS_NUM_THREADS=1
VAL="${VAL_DIR:-/mnt/SSD2/wsy/knee_multicoil/fastmri_3T_eval/val_knee/32dB}"
OUT="${OUT_ROOT:-/mnt/SSD2/wsy/PaDIS-MRI/PaDIS-MRI-recon/new_data/Knee_generalization}"
E0="${E0:-/mnt/SSD2/wsy/PaDIS-MRI/PaDIS-MRI-runs/消融实验/E0_agg_simplified_single_training-runs/brain/32dB/agg_single_rho0_gamma0_pad64_seed123_train/00000-aapm_3-uncond-ddpmpp-pedm-gpus1-batch4-fp32-agg-single-rho0p0-gamma0p0-train/network-snapshot-005003.pkl}"
OPA="${OPA:-/mnt/SSD2/wsy/PaDIS-MRI/PaDIS-MRI-runs/overlap_independent_training-runs/brain/32dB/overnight_overlap_independent_center_symmetric_lam2p5_active64_bgpu1_s16s32s64_p020305_b4_seed123_geomidentical_spatialuniform/00000-aapm_3-uncond-ddpmpp-pedm-gpus1-batch4-fp32-overlap-independent-center-lam2p5-p64-align-symmetric-geom-identical-spatial-uniform/network-snapshot-005000.pkl}"
scope="${SCOPE:-smoke}"
case "$scope" in
  smoke) ids=(--sample-indices 0); masks=(7) ;;
  full) ids=(); masks=(4 7) ;;
  *) echo "SCOPE=smoke or full" >&2; exit 2 ;;
esac
exp="${EXPERIMENT:-Knee_DPS47x5_$scope}"
[[ "$exp" != */* && "$exp" != . && "$exp" != .. ]] || exit 2
base="$OUT/$exp"
action="${1:-help}"
case "$action" in
  test) CUDA_VISIBLE_DEVICES="" python tests/test_knee_metrics.py; exit ;;
  E0|OPA) export CUDA_VISIBLE_DEVICES="${GPU:?Set GPU to one physical device index}"
    [[ "$GPU" =~ ^[0-9]+$ ]] || exit 2 ;;
  dry|metrics|pair) export CUDA_VISIBLE_DEVICES="" ;;
  *) echo 'bash bash/knee35.sh test|dry|E0|OPA|metrics|pair'; exit 2 ;;
esac
for r in "${masks[@]}"; do
  if [[ "$action" == pair ]]; then
    python eval/knee_pair.py --baseline "$base/E0/R$r" --candidate "$base/OPA/R$r" --val-dir "$VAL" --output-dir "$base/paired/R$r"
    continue
  fi
  for model in E0 OPA; do
    if [[ "$action" == metrics ]]; then
      python eval/knee_metrics.py --val-dir "$VAL" --mask-select "$r" "${ids[@]}" --recon-dir "$base/$model/R$r/evaluate/recons" --output-dir "$base/offline/$model/R$r"
      continue
    fi
    opts=()
    if [[ "$action" == dry ]]; then opts=(--dry-run); elif [[ "$model" != "$action" ]]; then continue; fi
    python eval/knee_run.py --network "${!model}" --val-dir "$VAL" --output-root "$OUT" \
      --experiment-name "$exp" --model-name "$model" --mask-select "$r" "${ids[@]}" \
      --posterior dps --num-steps 47 --inner-loops 5 --sigma-min 0.003 --sigma-max 1 \
      --rho 7 --zeta 3 --seed 123 --patch-size 64 --pad 64 --device cuda \
      --patch-batch "${PADIS_PATCH_BATCH:-49}" --patch-checkpoint "${PADIS_PATCH_CHECKPOINT:-0}" "${opts[@]}"
  done
done
