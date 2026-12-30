#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v torchrun >/dev/null
[[ -f train/padis-mri/training/training_loop.py ]] || { echo "请先将压缩包解压到完整项目根目录"; exit 1; }
data=${DATA_DIR:-/mnt/SSD/wsy/data/fastmri_train_batch0_pilot/brain_train_d384_s200/32dB}
[[ -s "$data/noisy.pt" ]] || { echo "Missing $data/noisy.pt"; exit 1; }
gpu_uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
[[ "$gpu_uuid" == GPU-* ]] || exit 1
pids=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ -n "$pids" ]]; then
    echo "卡 0 仍有计算进程，未启动。PID $pids"
    exit 1
fi
log=$(mktemp "$PWD/mpds_5000_gpu0_$(date +%Y%m%d_%H%M%S)_XXXXXX.log")
nohup env GPU="$gpu_uuid" MPDS_BETA=0.5 DURATION_MIMG=5 bash bash/run_codip_mpds.sh train >"$log" 2>&1 </dev/null &
pid=$!
echo "$pid" > "$log.pid"
echo "GPU 0 ($gpu_uuid)  PID $pid"
echo "tail -f '$log'"
sleep 2
if ! kill -0 "$pid" 2>/dev/null; then tail -30 "$log"; exit 1; fi
echo "后台进程已启动，请在日志核对 Training for 5000 kimg"
