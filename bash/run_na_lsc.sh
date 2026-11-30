#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-${CUDA_VISIBLE_DEVICES:-2}}
export PYTHONPATH="$PWD/train/padis-mri:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=disabled PADIS_PATCH_BATCH=${PADIS_PATCH_BATCH:-49} PADIS_PATCH_CHECKPOINT=0
unset PADIS_GT_SMOKE PADIS_LSC_PROFILE
mode=${1:-check}
base=${RESULT_ROOT:-/mnt/SSD2/wsy/PaDIS-MRI}
runs="$base/PaDIS-MRI-runs/LSC"
root="$runs/E0_NA_LSC_train_1000kimg"
entry=train/padis-mri/train_agg_simplified.py
case "$mode" in
check) exec python tools/check_na_lsc.py --device cuda ;;
profile)
    mkdir -p "$runs"
    stamp=$(mktemp -d "$runs/na_profile.XXXXXX")
    export NA_PROFILE_ROOT="$stamp"
    for backend in response grouped; do
        if ! PADIS_NA_BACKEND=$backend bash "$0" profile_one; then
            echo "$backend failed; inspect $stamp/$backend" >&2
        fi
    done
    python - "$stamp" "$runs/na_backend.txt" <<'ENDPROFILE'
import json, os, sys
from pathlib import Path
results = []
for path in Path(sys.argv[1]).glob('*/*/lsc_profile.json'):
    stats = json.loads(path.read_text())['summary']
    print(path, stats)
    results.append((stats['steady_sec_per_kimg'], stats['peak_allocated_GiB'], path.parents[1].name))
if not results:
    raise SystemExit('No backend completed the real short profile')
selected = min(results)[2]
tmp = Path(sys.argv[1])/'selection.txt'
tmp.write_text(selected)
os.replace(tmp,sys.argv[2])
print('Selected fastest completed backend:', selected)
ENDPROFILE
    exit ;;
train|profile_one|resume)
    data=${DATA_DIR:-/mnt/SSD/wsy/data/fastmri_train_batch0_pilot/brain_train_d384_s200/32dB}
    [[ -s "$data/noisy.pt" ]] || { echo "Missing $data/noisy.pt" >&2; exit 1; }
    extra=()
    duration=1
    if [[ $mode == profile_one ]]; then
        export PADIS_LSC_PROFILE=1
        root="${NA_PROFILE_ROOT:?}/${PADIS_NA_BACKEND:?}"
        # Also bound the duration if installed in a project missing the profiling hook.
        duration=.002
        grep -q 'if profile_lsc:' train/padis-mri/training/training_loop.py
    elif [[ $mode == resume ]]; then
        state=${2:?supply actual training-state-XXXXXX.pt}
        duration=${DURATION_MIMG:-1}
        python - "$state" "$duration" <<'PY'
from pathlib import Path
import json, re, sys
s = Path(sys.argv[1])
m = re.fullmatch(r'training-state-(\d+)\.pt', s.name)
if not m or not s.is_file() or not s.with_name(f'network-snapshot-{m[1]}.pkl').is_file():
    raise SystemExit('Expected an original training state and matching EMA snapshot')
cfg = json.loads((s.parent/'training_options.json').read_text())
if not cfg['network_kwargs'].get('na_lsc') or int(m[1]) >= 1000 * float(sys.argv[2]):
    raise SystemExit('Expected NA-LSC state below target duration')
PY
        target=$(python -c 'import sys; print(int(1000*float(sys.argv[1])))' "$duration")
        root="$runs/E0_NA_LSC_train_${target}kimg"
        extra+=(--resume="$state")
    fi
    if [[ $mode != profile_one && -z ${PADIS_NA_BACKEND:-} && -s "$runs/na_backend.txt" ]]; then
        export PADIS_NA_BACKEND=$(cat "$runs/na_backend.txt")
    fi
    echo "backend=${PADIS_NA_BACKEND:-response}"
    echo "GPU=$CUDA_VISIBLE_DEVICES output=$root"
    exec torchrun --standalone --nproc_per_node=1 "$entry" --na-lsc --desc=na-lsc \
        --outdir="$root" --data="$data" --cond=0 --arch=ddpmpp --precond=pedm --cbase=128 --cres=2,2,2 \
        --agg-rho=0 --agg-gamma=0 --agg-score-mode=multiply --batch=4 --batch-gpu=1 --lr=1e-4 --ema=.5 \
        --dropout=.05 --augment=0 --fp16=0 --real_p=.5 --padding=1 --pad_width=64 \
        --patch-list=16,32,64 --patch-probs=.2,.3,.5 --duration="$duration" --tick=10 --snap=50 --dump=50 \
        --workers=4 --seed=123 "${extra[@]}"
    ;;
deploy|verify|step|eval|analyze) ;;
*) echo 'Modes: check profile train resume deploy verify step eval analyze' >&2; exit 2 ;;
esac
src=$(python - "$root" "${2:-}" <<'PY'
from pathlib import Path
import json, re, sys
root = Path(sys.argv[1])
if sys.argv[2]:
    path = Path(sys.argv[2])
else:
    dirs = sorted(p.parent for p in root.glob('*/training_options.json'))
    if len(dirs) != 1:
        raise SystemExit(f'Found {len(dirs)} runs under {root}. Supply the actual EMA snapshot as argument 2.')
    paths = [p for p in dirs[0].glob('network-snapshot-*.pkl')
             if re.fullmatch(r'network-snapshot-\d+\.pkl',p.name) and abs(int(p.stem.split('-')[-1])-1000) <= 20]
    if len(paths) != 1:
        raise SystemExit('Specify the unique original EMA explicitly. Ambiguous or missing weights near 1000 kimg; pass the actual snapshot as argument 2.')
    path = min(paths,key=lambda p:(abs(int(p.stem.split('-')[-1])-1000),p.name))
if not path.is_file() or not re.fullmatch(r'network-snapshot-\d+\.pkl',path.name):
    raise SystemExit(f'Expected an unfused EMA snapshot: {path}')
cfg = json.loads((path.parent/'training_options.json').read_text())
if not cfg['network_kwargs'].get('na_lsc'):
    raise SystemExit(f'Expected NA-LSC: {path}')
print(path.resolve())
PY
)
fused="${src%.pkl}-na-deploy.pkl"
kimg=$(basename "$src" .pkl)
kimg=$((10#${kimg##*-}))
if [[ $mode == analyze ]]; then exec python tools/analyze_na_lsc.py "$src" --device cuda; fi
echo "Selected EMA: $src"
if [[ $mode == deploy ]]; then exec python tools/deploy_na_lsc.py "$src"; fi
[[ -s "$fused" ]] || { echo "Run deploy first: $fused" >&2; exit 1; }
if [[ $mode == verify ]]; then
    python tools/check_na_lsc.py --device cuda --compare "$src" "$fused"
    PYTHONPATH="$PWD/eval:$PYTHONPATH" exec python tools/na_lsc_dps_step.py "$src" --compare "$fused" --steps 47
fi
if [[ $mode == step ]]; then
    PYTHONPATH="$PWD/eval:$PYTHONPATH" exec python tools/na_lsc_dps_step.py "$fused" --steps 47
fi
[[ -s eval/post_eval_espirit.py ]] || { echo 'Missing ESPIRiT evaluator. Restore the archived project version with: cp -n tools/lsc_gr_support/post_eval_espirit.py eval/post_eval_espirit.py' >&2; exit 1; }
tag=$(sha256sum "$fused" | cut -c1-16)
snap=$(basename "$src" .pkl)
export VAL_DIR=${VAL_DIR:-/mnt/SSD2/wsy/brain_multicoil/fastmri_3T_eval/val_t1-flair_subsamp/32dB}
for mask in ${MASKS:-4 7}; do
    out="$base/PaDIS-MRI-recon/new_data/LSC/NA_LSC_${kimg}k_smin0p003/${snap}_${tag}_pb${PADIS_PATCH_BATCH}/R$mask"
    PADIS_NA_STATS=1 METHOD=NA_LSC CKPT_KIMG="$kimg" MODEL_PATH="$fused" MODEL_LABEL="E0_NA_LSC_$snap" GPU="$CUDA_VISIBLE_DEVICES" PROJECT_DIR="$PWD" \
        WDR_PROFILE=1 MASKS="$mask" OUT_ROOT="$out" SAMPLES="${SAMPLES:-26}" DPS_STEPS=47 DPS_INNER=5 \
        bash bash/eval_paired_sigma1_core.sh
    IFS=, read -ra samples <<< "${SAMPLES:-26}"
    for idx in "${samples[@]}"; do
        ev="$out/sample_$idx/evaluate"
        if [[ ! -s "$ev/comp_plots_espirit/results.json" ]]; then
            python eval/post_eval_espirit.py --recon-dir "$ev/recons" --val-dir "$VAL_DIR" \
                --plot-dir "$ev/comp_plots_espirit" --mask-select "$mask"
        fi
    done
    python tools/lsc_gr_metrics.py "$out" "$VAL_DIR"
done
