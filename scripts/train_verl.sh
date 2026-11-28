#!/usr/bin/env bash
# One training run = verl v0.6.1's OFFICIAL Qwen2.5-3B LoRA GRPO script, run unmodified,
# followed by the overrides listed below (Hydra keeps the LAST value given for a key).
#
#   bash scripts/train_verl.sh <method> <seed> [extra hydra overrides]
#
# Methods (all use the same official config; only the reward, or for `entropy` the official
# entropy_coeff knob, changes):
#   binary    GRPO baseline, reward 1 if correct else 0
#   entropy   binary reward + entropy bonus actor.entropy_coeff=ENTROPY_COEFF [0.001, the value
#             in verl's examples/tuning/*/qwen2-*_grpo-lora_* scripts]
#   coverage  poster "Frequency-based reward" (corrected pairwise coverage)
#   adaptive  poster "Adaptive balance reward"; needs QMIN (verl_ext/calibrate_qmin.py on binary)
#   passk2, invfreq   optional ablations
#
# Environment knobs [default]:
#   ALGO         [grpo]  official GRPO as in the script: advantage / group std, token-mean loss,
#                        KL loss 0.001 (low_var_kl). drgrpo: verl's documented Dr. GRPO switches
#                        (no std, seq-mean-token-sum-norm, no KL), under which coverage is unbiased.
#   MODEL        [qwen25_3b] or qwen3_4b
#   TOTAL_STEPS  [400]   SAVE_FREQ [100] (-1: no checkpoint, e.g. for the 20-step profile)
#   NGPUS [2]  TP [2]    hardware only; the official script assumes 2 GPUs with TP=2
#   MICRO        [official: 40] per-GPU micro batch; lower on OOM (same update, more accumulation)
#   ROLLOUT_N    [official: 5]  group size B (>= 3 for coverage/passk2)
#   ALPHA        [1]     collision weight; only meaningful for coverage
#   QMIN         []      accuracy target for adaptive (required for adaptive)
#   FORMAT_SCORE [0]     0.1 gives TinyZero's 0 / 0.1 / 1.0 tiers instead of plain 0/1
#   RUN_SUFFIX   []      appended to the run name, e.g. _profile
set -Eeuo pipefail
METHOD=${1:?usage: train_verl.sh <binary|entropy|coverage|adaptive|passk2|invfreq> <seed> [hydra overrides]}
SEED=${2:?usage: train_verl.sh <method> <seed>}
shift 2
case "$METHOD" in
    binary|entropy) REWARD=binary_reward ;;
    coverage|adaptive|passk2|invfreq) REWARD=${METHOD}_reward ;;
    *) echo "unknown method: $METHOD"; exit 2 ;;
esac
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "seed must be a non-negative integer"; exit 2; }
if [ "$METHOD" = adaptive ]; then
    [[ "${QMIN:-}" =~ ^[0-9]*\.?[0-9]+$ ]] \
        || { echo "adaptive needs QMIN, e.g. from python3 -m verl_ext.calibrate_qmin <binary run>/reward_log.jsonl"; exit 2; }
fi

REPO=$(cd "$(dirname "$0")/.." && pwd)
VERL_DIR=${VERL_DIR:-$REPO/third_party/verl}
VERL_COMMIT=d62da4950573d7a4b7ef2362337952e7ab59e78d
OFFICIAL=examples/grpo_trainer/run_qwen2_5-3b_gsm8k_grpo_lora.sh
ALGO=${ALGO:-grpo}
case "$ALGO" in grpo|drgrpo) ;; *) echo "ALGO must be grpo or drgrpo"; exit 2 ;; esac
MODEL=${MODEL:-qwen25_3b}
MODEL_DIR=${MODEL_DIR:-$REPO/models/$MODEL}
TOTAL_STEPS=${TOTAL_STEPS:-400}
SAVE_FREQ=${SAVE_FREQ:-100}
NGPUS=${NGPUS:-2}
TP=${TP:-2}
ALPHA=${ALPHA:-1}
RUN_ROOT=${RUN_ROOT:-$REPO/runs_verl}

# verl's script expands its arguments unquoted, so paths must not contain spaces.
[[ "$REPO$RUN_ROOT$MODEL_DIR" != *" "* ]] || { echo "paths must not contain spaces"; exit 2; }
[ "$(git -C "$VERL_DIR" rev-parse HEAD 2>/dev/null)" = "$VERL_COMMIT" ] \
    || { echo "verl v0.6.1 not found in $VERL_DIR; run scripts/setup_verl.sh"; exit 1; }
[ -z "$(git -C "$VERL_DIR" status --porcelain)" ] || { echo "verl checkout has local modifications"; exit 1; }
[ -d "$MODEL_DIR" ] || { echo "missing $MODEL_DIR; run scripts/setup_verl.sh --models"; exit 1; }
[ -f "$REPO/data_verl/train.parquet" ] || { echo "missing data_verl/; run scripts/setup_verl.sh"; exit 1; }

NAME=${MODEL}_${ALGO}_${METHOD}
[ "$ALPHA" = 1 ] || NAME=${NAME}_a${ALPHA}
NAME=${NAME}_s${SEED}${RUN_SUFFIX:-}
RUN_DIR=$RUN_ROOT/$NAME
[ ! -e "$RUN_DIR" ] || { echo "$RUN_DIR exists; start a new run (e.g. RUN_SUFFIX=_r2)"; exit 2; }

OVERRIDES=(
    # experiment definition: data and model
    data.train_files=$REPO/data_verl/train.parquet
    data.val_files=$REPO/data_verl/val.parquet
    actor_rollout_ref.model.path=$MODEL_DIR
    # the algorithmic change: the reward, computed by verl's whole-batch reward manager
    reward_model.reward_manager=batch
    custom_reward_function.path=$REPO/verl_ext/countdown_reward.py
    custom_reward_function.name=$REWARD
    # ALGO=grpo keeps the official GRPO settings untouched; ALGO=drgrpo is appended below
    # replicate seed: shuffled problem order, identical for every method that uses this seed
    data.shuffle=True
    data.seed=$SEED
    # budget, logging and checkpoints
    trainer.total_training_steps=$TOTAL_STEPS
    trainer.save_freq=$SAVE_FREQ
    trainer.max_actor_ckpt_to_keep=1
    trainer.project_name=countdown_coverage
    trainer.experiment_name=$NAME
    trainer.default_local_dir=$RUN_DIR/checkpoints
    trainer.rollout_data_dir=$RUN_DIR/rollouts
    trainer.validation_data_dir=$RUN_DIR/validation
    # hardware
    trainer.n_gpus_per_node=$NGPUS
    actor_rollout_ref.rollout.tensor_model_parallel_size=$TP
)
if [ "$ALGO" = drgrpo ]; then  # Dr. GRPO exactly as documented in verl docs/algo/grpo.md
    OVERRIDES+=("actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm"
                "actor_rollout_ref.actor.use_kl_loss=False"
                "algorithm.norm_adv_by_std_in_grpo=False")
fi
[ "$ALPHA" = 1 ] || OVERRIDES+=("+custom_reward_function.reward_kwargs.alpha=$ALPHA")
[ "${FORMAT_SCORE:-0}" = 0 ] || OVERRIDES+=("+custom_reward_function.reward_kwargs.format_score=$FORMAT_SCORE")
[ "$METHOD" != adaptive ] || OVERRIDES+=("+custom_reward_function.reward_kwargs.qmin=$QMIN")
[ "$METHOD" != entropy ] || OVERRIDES+=("actor_rollout_ref.actor.entropy_coeff=${ENTROPY_COEFF:-0.001}")
if [ -n "${MICRO:-}" ]; then
    OVERRIDES+=("actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$MICRO"
                "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$MICRO"
                "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$MICRO")
fi
[ -z "${ROLLOUT_N:-}" ] || OVERRIDES+=("actor_rollout_ref.rollout.n=$ROLLOUT_N")
case "$MODEL" in
    qwen25_3b) ;;
    qwen3_4b) OVERRIDES+=("+data.apply_chat_template_kwargs.enable_thinking=False") ;;
    *) echo "unknown MODEL: $MODEL"; exit 2 ;;
esac

if command -v flock >/dev/null; then  # one formal run per machine at a time
    exec 9>"${GPU_LOCK:-/tmp/countdown-coverage-gpu.lock}"
    flock -n 9 || { echo "another experiment holds the GPU lock"; exit 73; }
fi
mkdir -p "$RUN_DIR"
{
    echo "date=$(date -u +%FT%TZ)"
    echo "repo_commit=$(git -C "$REPO" rev-parse HEAD)"
    echo "repo_uncommitted_files=$(git -C "$REPO" status --porcelain | wc -l)"
    echo "verl_commit=$VERL_COMMIT"
    echo "algo=$ALGO method=$METHOD reward=$REWARD"
    echo "official_script=$OFFICIAL"
    echo "--- overrides appended after the official arguments ---"
    printf '%s\n' "${OVERRIDES[@]}" "$@"
} > "$RUN_DIR/launch.txt"

export WANDB_MODE=${WANDB_MODE:-offline} WANDB_DIR=$RUN_DIR
export COVERAGE_REWARD_LOG=$RUN_DIR/reward_log.jsonl
cd "$VERL_DIR"
bash "$OFFICIAL" "${OVERRIDES[@]}" "$@" 2>&1 | tee "$RUN_DIR/train.log"

# Keep the final adapter outside the rotating checkpoint directory.
FINAL=$RUN_DIR/checkpoints/global_step_$TOTAL_STEPS/actor/lora_adapter
if [ -f "$FINAL/adapter_model.safetensors" ]; then
    cp -r "$FINAL" "$RUN_DIR/final_adapter"
    echo "final adapter: $RUN_DIR/final_adapter"
else
    echo "no adapter at $FINAL (expected when SAVE_FREQ=-1)"
fi
