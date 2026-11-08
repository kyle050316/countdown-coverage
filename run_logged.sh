#!/usr/bin/env bash
set -Eeuo pipefail
cd /workspace/countdown-coverage
label=${1:?Specify a run label}
shift
[[ "$label" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
mkdir -p logs runs eval
[ ! -e "logs/$label.log" ] || { echo 'Use a new run label'; exit 2; }
exec 9>/workspace/countdown-gpu.lock
flock -n 9 || { echo 'Another experiment holds the GPU lock'; exit 73; }
exec > "logs/$label.log" 2>&1
trap 'result=$?; printf "%s\n" "$result" > "logs/$label.exit"' EXIT
export HF_HOME=/workspace/.hf_home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
.venv/bin/python -u train.py "$@" --model-path "$HF_HOME/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
