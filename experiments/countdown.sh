#!/usr/bin/env bash
# 400 updates on Qwen2.5-3B-Instruct, followed by evaluation at seed 1000.
set -eu
cd "$(dirname "$0")/.."

method=${1:?Choose binary, entropy, coverage, or adaptive}
seed=0
export MODEL=qwen25_3b ALGO=grpo NGPUS=1 TP=1 MICRO=8 LR=6e-6
export ALPHA=1 FORMAT_SCORE=0 RUN_SUFFIX="${RUN_SUFFIX:-}"
export TOTAL_STEPS=400 SAVE_FREQ=50 ROLLOUT_N=5 VAL_EVERY=25 VAL_N=16
export WANDB_MODE=offline SAMPLES=64 EVAL_SEED=1000 SPLIT=test
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

case "$method" in
    binary|coverage) ;;
    entropy) export ENTROPY_COEFF=0.001 ;;
    adaptive) export QMIN=0.3835 ;;
    *) echo "Unknown method: $method" >&2; exit 2 ;;
esac

run_name="${MODEL}_${ALGO}_${method}_lr${LR}_s${seed}${RUN_SUFFIX}"
bash scripts/train_verl.sh "$method" "$seed" \
    data.train_batch_size=16 data.max_response_length=1024 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=fp32 \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.max_num_seqs=1024 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.top_p=1.0 \
    trainer.total_epochs=15

bash scripts/eval_verl.sh "$run_name"
