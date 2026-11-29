#!/usr/bin/env bash
# Resumable single-GPU pipeline for Colab (seed 0 by default). Everything that must survive a
# VM reset lives on Google Drive under STORE: run directories with verl checkpoints every
# SAVE_FREQ steps, reward logs, rollouts, evaluations, the step-count/q_min decisions and a
# time ledger. After a reset, start a new session, mount Drive, and run the SAME command:
# finished stages are skipped and an interrupted run resumes from its latest checkpoint.
#
#   bash scripts/colab_pipeline.sh 2>&1 | tee -a /content/drive/MyDrive/countdown_coverage/logs/pipeline.log
#
# Order (priority): probe -> 20-step profile -> initial model on the test set (the reference,
# ~20 min) -> binary -> coverage -> adaptive -> entropy, each followed by its held-out evaluation
# and a refreshed paired comparison (eval_verl/compare_s<seed>.json, reference: binary).
# Without Drive, set STORE to a VM path (e.g. /content/countdown_store): every finished stage is
# then packed into SYNC (/content/sync/<stage>.tgz, plus state.tgz) for scripts/colab_sync.sh, and
# scripts/colab_restore.sh puts the downloaded packs back onto a new VM before rerunning.
# Several VMs can share the work: give each its own METHODS (adaptive must run where binary ran,
# after it, because its q_min comes from that binary run). LR (e.g. 6e-6) sets the actor learning
# rate for the formal runs; their run names, stage markers, q_min and comparison get the tag _lr<LR>.
# Give each VM its own DRIVE_STORE (e.g. MyDrive/countdown_coverage/vm1, .../vm2): shared files such as
# decisions.json and logs/ledger.jsonl would otherwise overwrite each other in one mirror folder.
# Knobs: STORE  SEED [0]  METHODS  LR  BUDGET_HOURS [36]  TRAIN_HOURS [28]  REQUIRE_WANDB [1]
#        WANDB_WAIT_MIN [120]  VAL_EVERY [25]  MAX_STEPS [400]
set -Eeuo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
STORE=${STORE:-/content/drive/MyDrive/countdown_coverage}
SEED=${SEED:-0}
METHODS=${METHODS:-binary coverage adaptive entropy}
BUDGET_HOURS=${BUDGET_HOURS:-36}
TRAIN_HOURS=${TRAIN_HOURS:-28}
MAX_STEPS=${MAX_STEPS:-400}
MODEL=${MODEL:-qwen25_3b}
ALGO=${ALGO:-grpo}
TAG=${LR:+_lr$LR}     # LR is exported to train_verl.sh, which tags run names the same way
[ -z "${LR:-}" ] || export LR
cd "$REPO"

SYNC=${SYNC:-/content/sync}
case "$STORE" in
    /content/drive/*) [ -d /content/drive/MyDrive ] || { echo "Google Drive is not mounted; run: colab drivemount -s <session>"; exit 3; } ;;
    *) echo "WARNING: STORE=$STORE is on the VM disk and is lost with the VM. Finished stages are packed"
       echo "         into $SYNC/*.tgz; download them with scripts/colab_sync.sh (restore: scripts/colab_restore.sh)." ;;
esac
[[ "$STORE" != *" "* ]] || { echo "STORE must not contain spaces"; exit 2; }
DRIVE_STORE=${DRIVE_STORE:-/content/drive/MyDrive/countdown_coverage}
if [[ "$STORE" != /content/drive/* ]]; then
    # New VM after a reset: bring back the Drive mirror (incl. the latest complete checkpoints).
    if [ ! -e "$STORE/logs/ledger.jsonl" ] && [ -e "$DRIVE_STORE/logs/ledger.jsonl" ]; then
        STORE=$STORE DRIVE_STORE=$DRIVE_STORE bash "$REPO/scripts/drive_mirror.sh" restore
    fi
    # Mirror STORE to Drive in the background; it starts copying as soon as Drive gets mounted.
    if ! pgrep -f "drive_mirror.sh loop" >/dev/null; then
        mkdir -p "$STORE/logs"
        STORE=$STORE DRIVE_STORE=$DRIVE_STORE setsid nohup bash "$REPO/scripts/drive_mirror.sh" loop \
            >> "$STORE/logs/drive_mirror.log" 2>&1 < /dev/null &
    fi
fi
mkdir -p "$STORE/runs_verl" "$STORE/eval_verl" "$STORE/logs" "$SYNC"
export RUN_ROOT=$STORE/runs_verl EVAL_ROOT=$STORE/eval_verl NGPUS=1 TP=1 MODEL ALGO
export WANDB_PROJECT=${WANDB_PROJECT:-countdown_coverage}
DECISIONS=$STORE/decisions.json
LEDGER=$STORE/logs/ledger.jsonl

bash "$REPO/scripts/setup_colab.sh"          # no-op if this VM is already set up
# shellcheck disable=SC1091
source "${VENV:-/content/venv312}/bin/activate"
cp -f "$REPO/environment-verl-lock.txt" "$STORE/logs/" 2>/dev/null || true

MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
GPU_ARGS=()
if [ "$MEM" -ge 70000 ]; then export MICRO=${MICRO:-16}
else export MICRO=${MICRO:-8}; GPU_ARGS=(actor_rollout_ref.rollout.gpu_memory_utilization=0.5); fi
echo "GPU memory ${MEM} MiB -> MICRO=$MICRO ${GPU_ARGS[*]:-}"

decision() {  # decision KEY [VALUE]: read, or write once (never overwritten)
    python3 - "$DECISIONS" "$@" <<'EOF'
import json, sys, time
path, key = sys.argv[1], sys.argv[2]
try:
    d = json.load(open(path))
except FileNotFoundError:
    d = {}
if len(sys.argv) > 3 and key not in d:
    d[key] = json.loads(sys.argv[3])
    d.setdefault('declared_at', {})[key] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    json.dump(d, open(path, 'w'), indent=2)
print('' if d.get(key) is None else d[key])
EOF
}
used_hours() {
    python3 -c 'import json,sys
try: print(round(sum(json.loads(l)["seconds"] for l in open(sys.argv[1]) if l.strip())/3600, 3))
except FileNotFoundError: print(0)' "$LEDGER"
}
stage() {  # stage NAME CMD...: run once, record duration (also of failed attempts)
    local name=$1; shift
    if [ -f "$STORE/logs/$name.done" ]; then echo "[skip] $name"; return 0; fi
    echo "[start] $name $(date -u +%FT%TZ) (used $(used_hours) h of $BUDGET_HOURS)"
    local t0=$SECONDS status=0
    "$@" || status=$?
    printf '{"stage": "%s", "seconds": %d, "status": %d, "end": "%s"}\n' \
        "$name" $((SECONDS - t0)) "$status" "$(date -u +%FT%TZ)" >> "$LEDGER"
    [ "$status" = 0 ] || { echo "[fail] $name (exit $status)"; exit "$status"; }
    touch "$STORE/logs/$name.done"
    echo "[done] $name"
}
budget_ok() {  # budget_ok HOURS_NEEDED
    python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) + float(sys.argv[2]) <= float(sys.argv[3]) else 1)' \
        "$(used_hours)" "$1" "$BUDGET_HOURS"
}
evaluate() {  # evaluate TARGET [ENV...]: skip when the output already exists on Drive
    local target=$1; shift
    local name=$target split=${SPLIT:-test} n=${SAMPLES:-64}
    for kv in "$@"; do case "$kv" in SPLIT=*) split=${kv#SPLIT=} ;; SAMPLES=*) n=${kv#SAMPLES=} ;; esac; done
    [ "$target" != initial ] || name=${MODEL}_initial
    if [ -f "$EVAL_ROOT/${name}_${split}_n${n}.jsonl" ]; then echo "evaluation exists: ${name}_${split}_n${n}"; return 0; fi
    env "$@" bash "$REPO/scripts/eval_verl.sh" "$target"
}
export_stage() {  # export_stage NAME RELPATH...: pack a finished stage (without checkpoints) for download
    local name=$1; shift
    local paths=() p
    for p in "$@"; do [ -e "$STORE/$p" ] && paths+=("$p"); done
    if [ ! -f "$SYNC/$name.tgz" ] && [ "${#paths[@]}" -gt 0 ]; then
        tar -czf "$SYNC/$name.tgz.part" -C "$STORE" --exclude=checkpoints "${paths[@]}" && mv "$SYNC/$name.tgz.part" "$SYNC/$name.tgz"
    fi
    paths=()
    for p in logs decisions.json eval_verl/wandb eval_verl/compare${TAG}_s${SEED}.json; do [ -e "$STORE/$p" ] && paths+=("$p"); done
    tar -czf "$SYNC/state.tgz.part" -C "$STORE" "${paths[@]}" && mv "$SYNC/state.tgz.part" "$SYNC/state.tgz"
}
train_with_retry() {  # train_with_retry METHOD [ENV...]: on CUDA OOM, halve MICRO and resume
    local m=$1; shift
    local micro=$MICRO attempt log
    log=$RUN_ROOT/${MODEL}_${ALGO}_${m}${TAG}_s${SEED}/train.log
    for attempt in 1 2 3; do
        if env RESUME=1 MICRO="$micro" TOTAL_STEPS="$STEPS" "$@" \
            bash "$REPO/scripts/train_verl.sh" "$m" "$SEED" "${GPU_ARGS[@]}"; then
            return 0
        fi
        if [ "$micro" -gt 2 ] && grep -q -E "CUDA out of memory|OutOfMemoryError" "$log" 2>/dev/null; then
            micro=$((micro / 2))
            echo "[oom] $m attempt $attempt ran out of memory; resuming from the latest checkpoint with MICRO=$micro"
            ray stop --force >/dev/null 2>&1 || true
            sleep 20
        else
            return 1
        fi
    done
    return 1
}
compare_all() {  # paired comparison of every evaluated method (needs at least two)
    local files=() m f
    for m in $METHODS; do
        f=$EVAL_ROOT/${MODEL}_${ALGO}_${m}${TAG}_s${SEED}_test_n64.jsonl
        [ -f "$f" ] && files+=("$f")
    done
    [ "${#files[@]}" -ge 2 ] || return 0
    (cd "$REPO" && python3 analyze.py compare --classes data/test_classes.jsonl \
        --out "$EVAL_ROOT/compare${TAG}_s${SEED}.json" --files "${files[@]}" > /dev/null) \
        && echo "comparison: $EVAL_ROOT/compare${TAG}_s${SEED}.json (${#files[@]} methods)"
}
wandb_ready() {  # the netrc host differs between wandb versions, so ask wandb itself
    [ -n "${WANDB_API_KEY:-}" ] || python3 -c 'import sys, wandb; sys.exit(0 if wandb.Api(timeout=15).api_key else 1)' 2>/dev/null
}

# 1. initial model on the validation set (accuracy and diversity at temperature 1)
stage probe evaluate initial SPLIT=val SAMPLES=16
export_stage probe eval_verl/${MODEL}_initial_val_n16.jsonl eval_verl/${MODEL}_initial_val_n16.jsonl.summary.json

# 2. 20-step profile (discarded), then the step count, declared once for every method and seed
stage profile env RESUME=1 TOTAL_STEPS=20 SAVE_FREQ=-1 RUN_SUFFIX=_profile VAL_EVERY=1000 \
    bash "$REPO/scripts/train_verl.sh" coverage "$SEED" "${GPU_ARGS[@]}"
export_stage profile runs_verl/${MODEL}_${ALGO}_coverage_s${SEED}_profile
if [ -z "$(decision steps)" ]; then
    T=$(python3 - "$RUN_ROOT/${MODEL}_${ALGO}_coverage_s${SEED}_profile/train.log" <<'EOF'
import re, statistics, sys
times = [float(x) for x in re.findall(r'timing_s/step:([0-9.]+)', open(sys.argv[1]).read())]
assert len(times) >= 10, f'only {len(times)} step timings found'
print(round(statistics.median(times[5:] if len(times) > 8 else times), 2))
EOF
)
    N=$(echo $METHODS | wc -w | tr -d ' ')
    S=$(python3 -c 'import sys; t, h, n, cap = map(float, sys.argv[1:]); print(int(min(cap, (h*3600/n/t)//50*50)))' \
        "$T" "$TRAIN_HOURS" "$N" "$MAX_STEPS")
    [ "$S" -ge 100 ] || { echo "only $S steps fit the budget (t=${T}s); stopping for a decision"; exit 5; }
    decision t_step "$T" >/dev/null
    decision steps "$S" >/dev/null
fi
STEPS=$(decision steps)
T=$(decision t_step)
echo "declared: $STEPS steps per run (profile ${T}s/step)"

if [ "${REQUIRE_WANDB:-1}" = 1 ] && ! wandb_ready; then
    echo "W&B is not logged in on this VM; waiting up to ${WANDB_WAIT_MIN:-120} min (run 'wandb login' here)"
    for _ in $(seq "${WANDB_WAIT_MIN:-120}"); do wandb_ready && break; sleep 60; done
    wandb_ready || { echo "still not logged in to W&B; stopping"; exit 4; }
fi

# 3. initial model on the test set: the common reference, cheap, so before the formal runs
stage eval_initial evaluate initial
export_stage eval_initial eval_verl/${MODEL}_initial_test_n64.jsonl eval_verl/${MODEL}_initial_test_n64.jsonl.summary.json

# 4. formal runs, each evaluated right after training
for m in $METHODS; do
    NAME=${MODEL}_${ALGO}_${m}${TAG}_s${SEED}
    EXTRA=()
    if [ "$m" = adaptive ]; then
        if [ -z "$(decision qmin$TAG)" ]; then
            B=$RUN_ROOT/${MODEL}_${ALGO}_binary${TAG}_s${SEED}/reward_log.jsonl
            [ -f "$STORE/logs/train_binary$TAG.done" ] || { echo "adaptive needs the finished binary$TAG run for q_min"; exit 6; }
            Q=$(python3 -m verl_ext.calibrate_qmin "$B" | python3 -c 'import json,sys; print(round(json.load(sys.stdin)["q_min"], 4))')
            decision "qmin$TAG" "$Q" >/dev/null
        fi
        EXTRA=(QMIN="$(decision "qmin$TAG")")
        echo "declared q_min$TAG=$(decision "qmin$TAG")"
    fi
    if [ ! -f "$STORE/logs/train_$m$TAG.done" ]; then
        DONE_STEP=$(tr -dc '0-9' < "$RUN_ROOT/$NAME/checkpoints/latest_checkpointed_iteration.txt" 2>/dev/null || true)
        NEED=$(python3 -c 'import sys; print((float(sys.argv[1]) - float(sys.argv[2] or 0)) * float(sys.argv[3]) / 3600 + 0.5)' \
            "$STEPS" "${DONE_STEP:-0}" "$T")
        budget_ok "$NEED" || { echo "budget: $(used_hours) h used, $NEED h needed for $NAME; stopping"; exit 0; }
    fi
    stage "train_$m$TAG" train_with_retry "$m" "${EXTRA[@]}"
    export_stage "train_$m$TAG" "runs_verl/$NAME"
    stage "eval_$m$TAG" evaluate "$NAME"
    compare_all || echo "comparison failed after $m (continuing)"
    export_stage "eval_$m$TAG" "eval_verl/${NAME}_test_n64.jsonl" "eval_verl/${NAME}_test_n64.jsonl.summary.json"
done

# 5. final comparison
compare_all || echo "final comparison failed"
touch "$STORE/logs/final.done"
export_stage final
# A mirror loop that is already running picks up the final state on its next round, into ITS folder
# (it may have been started with another DRIVE_STORE than this pipeline).
if [[ "$STORE" != /content/drive/* ]] && ! pgrep -f "drive_mirror.sh loop" >/dev/null; then
    STORE=$STORE DRIVE_STORE=$DRIVE_STORE bash "$REPO/scripts/drive_mirror.sh" once
fi
echo "pipeline finished; used $(used_hours) h"
