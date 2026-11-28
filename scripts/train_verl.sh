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
#   TOTAL_STEPS  [400]   SAVE_FREQ [50] (-1: no checkpoint, e.g. for the 20-step profile)
#   RESUME       [0]     1: continue an existing run from its latest checkpoint (exact verl resume)
#   RUN_ROOT     [repo/runs_verl]  put it on persistent storage (Google Drive on Colab)
#   NGPUS [2]  TP [2]    hardware only; the official script assumes 2 GPUs with TP=2
#   MICRO        [official: 40] per-GPU micro batch; lower on OOM (same update, more accumulation)
#   ROLLOUT_N    [official: 5]  group size B (>= 3 for coverage/passk2)
#   ALPHA        [1]     collision weight; only meaningful for coverage
#   QMIN         []      accuracy target for adaptive (required for adaptive)
#   FORMAT_SCORE [0]     0.1 gives TinyZero's 0 / 0.1 / 1.0 tiers instead of plain 0/1
#   LR           [official: 3e-6]  actor learning rate; when set, the run name gets _lr<LR>
#                        (verl's LoRA docs advise ~10x the full-fine-tuning rate)
#   RUN_SUFFIX   []      appended to the run name, e.g. _profile
#   VAL_EVERY [25]  VAL_N [16]   dev-set monitoring: every VAL_EVERY steps (and before step 1)
#                        sample VAL_N responses at temperature 1 for each of 64 dev problems
#   WANDB_PROJECT [countdown_coverage]  WANDB_ENTITY []  WANDB_MODE [online if logged in, else offline]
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
SAVE_FREQ=${SAVE_FREQ:-50}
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
[ -f "$REPO/data_verl/train.parquet" ] && [ -f "$REPO/data_verl/dev.parquet" ] \
    || { echo "missing data_verl/{train,dev}.parquet; run scripts/setup_verl.sh"; exit 1; }

NAME=${MODEL}_${ALGO}_${METHOD}
[ "$ALPHA" = 1 ] || NAME=${NAME}_a${ALPHA}
if [ -n "${LR:-}" ]; then
    [[ "$LR" =~ ^[0-9]*\.?[0-9]+(e-?[0-9]+)?$ ]] || { echo "LR must be a number like 6e-6"; exit 2; }
    NAME=${NAME}_lr${LR}
fi
NAME=${NAME}_s${SEED}${RUN_SUFFIX:-}
RUN_DIR=$RUN_ROOT/$NAME
RESUME_STEP=
if [ -e "$RUN_DIR" ]; then
    [ "${RESUME:-0}" = 1 ] || { echo "$RUN_DIR exists; RESUME=1 continues it, or start a new run (RUN_SUFFIX=_r2)"; exit 2; }
    if [ -f "$RUN_DIR/final_adapter/adapter_model.safetensors" ]; then
        echo "$NAME already finished"; exit 0
    fi
    if [ -f "$RUN_DIR/checkpoints/latest_checkpointed_iteration.txt" ]; then
        RESUME_STEP=$(tr -dc '0-9' < "$RUN_DIR/checkpoints/latest_checkpointed_iteration.txt")
    fi
    if [ -z "$RESUME_STEP" ]; then  # interrupted before the first checkpoint: start over
        mv "$RUN_DIR" "$RUN_DIR.failed_$(date -u +%Y%m%dT%H%M%SZ)"
        echo "no checkpoint in $RUN_DIR; moved it aside and starting $NAME from step 0"
    fi
fi

OVERRIDES=(
    # experiment definition: data and model
    data.train_files=$REPO/data_verl/train.parquet
    data.val_files=$REPO/data_verl/dev.parquet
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
    trainer.project_name=${WANDB_PROJECT:-countdown_coverage}
    trainer.experiment_name=$NAME
    # dev-set monitoring of accuracy and diversity (sampled like training, not greedy)
    trainer.val_before_train=True
    trainer.test_freq=${VAL_EVERY:-25}
    actor_rollout_ref.rollout.val_kwargs.n=${VAL_N:-16}
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0
    actor_rollout_ref.rollout.val_kwargs.top_k=-1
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
[ -z "${LR:-}" ] || OVERRIDES+=("actor_rollout_ref.actor.optim.lr=$LR")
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
# Settings that define the experiment; hardware-only knobs may change between attempts.
CONFIG=$(printf '%s\n' "ALGO=$ALGO" "${OVERRIDES[@]}" "$@" \
    | grep -v -E 'micro_batch_size_per_gpu|gpu_memory_utilization|n_gpus_per_node|tensor_model_parallel_size' || true)
if [ -n "$RESUME_STEP" ]; then
    # verl's default resume_mode=auto continues from the latest checkpoint in default_local_dir
    # (model, optimizer, scheduler, RNG and dataloader state). Refuse if the setup changed.
    [ "$CONFIG" = "$(cat "$RUN_DIR/config.txt")" ] || { echo "config differs from $RUN_DIR/config.txt; not resuming"; exit 2; }
    attempt=$(find "$RUN_DIR" -maxdepth 1 -name 'train.attempt*.log' | wc -l | tr -d ' ')
    [ ! -f "$RUN_DIR/train.log" ] || mv "$RUN_DIR/train.log" "$RUN_DIR/train.attempt$((attempt + 1)).log"
    # Keep only reward-log records up to the checkpoint; later steps are recomputed.
    python3 - "$RUN_DIR/reward_log.jsonl" "$RESUME_STEP" <<'EOF'
import json, sys, time
path, step = sys.argv[1], int(sys.argv[2])
lines = [l for l in open(path) if l.strip()]
keep = [l for l in lines if json.loads(l).get('kind') != 'train' or json.loads(l)['step'] <= step]
open(path + f'.before_resume_{step}_{int(time.time())}', 'w').writelines(lines)
open(path, 'w').writelines(keep)
EOF
    export COVERAGE_RESUME_STEP=$RESUME_STEP
    echo "resuming $NAME from step $RESUME_STEP (attempt $((attempt + 2)))" | tee -a "$RUN_DIR/launch.txt"
else
    mkdir -p "$RUN_DIR"
    printf '%s\n' "$CONFIG" > "$RUN_DIR/config.txt"
fi
{
    echo "date=$(date -u +%FT%TZ)"
    echo "repo_commit=$(git -C "$REPO" rev-parse HEAD)"
    echo "repo_uncommitted_files=$(git -C "$REPO" status --porcelain | wc -l)"
    echo "verl_commit=$VERL_COMMIT"
    echo "algo=$ALGO method=$METHOD reward=$REWARD"
    echo "official_script=$OFFICIAL"
    echo "--- overrides appended after the official arguments ---"
    printf '%s\n' "${OVERRIDES[@]}" "$@"
} >> "$RUN_DIR/launch.txt"

# Logged in to W&B? Ask wandb itself: `wandb login` writes ~/.netrc, but the host it uses changes
# between versions (api.wandb.ai, or api.forge.coreweave.com in wandb 0.31).
wandb_logged_in() {
    [ -n "${WANDB_API_KEY:-}" ] || python3 - <<'PY' 2>/dev/null
import sys
try:
    import wandb
    sys.exit(0 if wandb.Api(timeout=15).api_key else 1)
except Exception:
    sys.exit(1)
PY
}
if [ -z "${WANDB_MODE:-}" ]; then  # online when this machine is logged in to W&B
    if wandb_logged_in; then
        WANDB_MODE=online
    else
        WANDB_MODE=offline
        echo "W&B: not logged in; logging offline to $RUN_DIR/wandb (upload later with: wandb sync <dir>)"
    fi
fi
echo "wandb_mode=$WANDB_MODE project=${WANDB_PROJECT:-countdown_coverage}" >> "$RUN_DIR/launch.txt"
# Every attempt of a run (fresh or resumed) is its own W&B run in the group named after the run.
export WANDB_MODE WANDB_DIR=$RUN_DIR WANDB_RUN_GROUP=$NAME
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
