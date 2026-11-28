#!/usr/bin/env bash
# Held-out evaluation with fixed sampling settings for every model.
#
#   bash scripts/eval_verl.sh initial            # pre-RL model (MODEL=qwen25_3b by default)
#   bash scripts/eval_verl.sh qwen25_3b_grpo_coverage_s0
#
# Knobs: SPLIT [test]  SAMPLES [64]  EVAL_SEED [1000]  TP [1]  MODEL (for "initial" only)
set -Eeuo pipefail
TARGET=${1:?usage: eval_verl.sh <initial|run name under runs_verl/>}
REPO=$(cd "$(dirname "$0")/.." && pwd)
SPLIT=${SPLIT:-test}
SAMPLES=${SAMPLES:-64}
EVAL_SEED=${EVAL_SEED:-1000}
ADAPTER=()
if [ "$TARGET" = initial ]; then
    MODEL=${MODEL:-qwen25_3b}
    NAME=${MODEL}_initial
else
    case "$TARGET" in
        qwen25_3b_*) MODEL=qwen25_3b ;;
        qwen3_4b_*) MODEL=qwen3_4b ;;
        *) echo "cannot infer the model from run name $TARGET"; exit 2 ;;
    esac
    [ -f "$REPO/runs_verl/$TARGET/final_adapter/adapter_model.safetensors" ] \
        || { echo "missing runs_verl/$TARGET/final_adapter"; exit 1; }
    ADAPTER=(--adapter "$REPO/runs_verl/$TARGET/final_adapter")
    NAME=$TARGET
fi
cd "$REPO"
python3 -m verl_ext.eval_vllm --model "$MODEL" --model-path "$REPO/models/$MODEL" "${ADAPTER[@]}" \
    --split "$SPLIT" --samples "$SAMPLES" --seed "$EVAL_SEED" --tp "${TP:-1}" \
    --out "$REPO/eval_verl/${NAME}_${SPLIT}_n${SAMPLES}.jsonl"
