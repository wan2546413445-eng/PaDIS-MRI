#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${GPU:?Specify GPU}" "${WEIGHTS:?Specify WEIGHTS}" "${RESULTS:?Specify RESULTS}"
export CUDA_VISIBLE_DEVICES="$GPU" MPLBACKEND=Agg
export PYTHONPATH="$PWD:$PWD/train/padis-mri:$PWD/eval${PYTHONPATH:+:$PYTHONPATH}"
unset NOISE_DIR NOISE_COVARIANCE NOISE_COMPLEX_VAR
mode=${1:?short, full or train}
case "$mode" in
    short|full) data=${VAL_DIR:?Set VAL_DIR}; suffix=-fused; run=(python);;
    train) data=${DATA_DIR:?Set DATA_DIR}; suffix=''; run=(torchrun --standalone --nproc_per_node=1);;
    *) exit 2;;
esac
mkdir -p "$RESULTS"
for tag in base pair; do
    file="$WEIGHTS/$tag$suffix.pkl"
    if [[ "$mode" != train ]]; then
        if [[ "$tag" == base ]]; then file=${BASE_FUSED:-$file}; else file=${PAIR_FUSED:-$file}; fi
    fi
    "${run[@]}" eval/sdd_pair/bench.py "$mode" "$tag" "$file" "$data" "$RESULTS/$mode-$tag.json" \
        --index "${INDEX:-0}" --mask "${MASK:-4}" --repeats "${REPEATS:-3}"
done
python eval/sdd_pair/compare.py "$RESULTS/$mode-base.json" "$RESULTS/$mode-pair.json"
