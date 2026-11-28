#!/usr/bin/env bash
# Held-out evaluation with fixed sampling settings for every model.
#
#   bash scripts/eval_verl.sh initial            # pre-RL model (MODEL=qwen25_3b by default)
#   bash scripts/eval_verl.sh qwen25_3b_grpo_coverage_s0
#
# Knobs: SPLIT [test]  SAMPLES [64]  EVAL_SEED [1000]  TP [1]  MODEL (for "initial" only)
#        RUN_ROOT [repo/runs_verl]  EVAL_ROOT [repo/eval_verl]  GPU_MEM [0.85]
#        WANDB_PROJECT: if set and W&B is logged in, the summary is logged as run <name>-<split>
set -Eeuo pipefail
TARGET=${1:?usage: eval_verl.sh <initial|run name under runs_verl/>}
REPO=$(cd "$(dirname "$0")/.." && pwd)
SPLIT=${SPLIT:-test}
SAMPLES=${SAMPLES:-64}
EVAL_SEED=${EVAL_SEED:-1000}
RUN_ROOT=${RUN_ROOT:-$REPO/runs_verl}
EVAL_ROOT=${EVAL_ROOT:-$REPO/eval_verl}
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
    [ -f "$RUN_ROOT/$TARGET/final_adapter/adapter_model.safetensors" ] \
        || { echo "missing $RUN_ROOT/$TARGET/final_adapter"; exit 1; }
    ADAPTER=(--adapter "$RUN_ROOT/$TARGET/final_adapter")
    NAME=$TARGET
fi
cd "$REPO"
python3 -m verl_ext.eval_vllm --model "$MODEL" --model-path "$REPO/models/$MODEL" "${ADAPTER[@]}" \
    --split "$SPLIT" --samples "$SAMPLES" --seed "$EVAL_SEED" --tp "${TP:-1}" --gpu-mem "${GPU_MEM:-0.85}" \
    ${WANDB_PROJECT:+--wandb-project "$WANDB_PROJECT" --wandb-group "$NAME"} \
    --out "$EVAL_ROOT/${NAME}_${SPLIT}_n${SAMPLES}.jsonl"
