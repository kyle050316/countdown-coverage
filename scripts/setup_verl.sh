#!/usr/bin/env bash
# Pinned verl checkout, pinned model snapshots and verl-format data.
# Run inside the official verl image (see EXPERIMENT_PLAN_V2.md, section 4):
#   verlai/verl:app-verl0.5-transformers4.55.4-vllm0.10.0-mcore0.13.0-te2.2
#
#   bash scripts/setup_verl.sh            # verl v0.6.1 + data_verl/
#   bash scripts/setup_verl.sh --models   # additionally download both pinned models
set -Eeuo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
VERL_DIR=${VERL_DIR:-$REPO/third_party/verl}
VERL_TAG=v0.6.1
VERL_COMMIT=d62da4950573d7a4b7ef2362337952e7ab59e78d

if [ ! -d "$VERL_DIR/.git" ]; then
    git clone https://github.com/volcengine/verl.git "$VERL_DIR"
fi
git -C "$VERL_DIR" fetch --quiet origin tag "$VERL_TAG"
git -C "$VERL_DIR" -c advice.detachedHead=false checkout --quiet "$VERL_TAG"
actual=$(git -C "$VERL_DIR" rev-parse HEAD)
[ "$actual" = "$VERL_COMMIT" ] || { echo "verl checkout is $actual, expected $VERL_COMMIT"; exit 1; }
[ -z "$(git -C "$VERL_DIR" status --porcelain)" ] || { echo "verl checkout has local modifications"; exit 1; }
# The image already provides torch/vLLM/flash-attn; install verl itself only.
if command -v uv >/dev/null && [ -n "${VIRTUAL_ENV:-}" ]; then
    uv pip install -q --no-deps -e "$VERL_DIR"
else
    python3 -m pip install --no-deps -e "$VERL_DIR"
fi

cd "$REPO"
python3 -m verl_ext.make_parquet --data data --out data_verl

if [ "${1:-}" = "--models" ]; then
    python3 - <<'EOF'
from huggingface_hub import snapshot_download
from verl_ext.task import MODELS, ROOT
for name, spec in MODELS.items():
    path = snapshot_download(spec['repo'], revision=spec['revision'], local_dir=ROOT / 'models' / name)
    print(name, spec['repo'], spec['revision'], '->', path)
EOF
fi

python3 - <<'EOF'
import importlib.metadata as md
for p in ('verl', 'torch', 'vllm', 'transformers', 'peft', 'ray', 'hydra-core', 'flash-attn'):
    try:
        print(f'{p}=={md.version(p)}')
    except md.PackageNotFoundError:
        print(f'{p}: not installed')
EOF
if command -v uv >/dev/null && [ -n "${VIRTUAL_ENV:-}" ]; then
    uv pip freeze > "$REPO/environment-verl-lock.txt"
else
    python3 -m pip freeze > "$REPO/environment-verl-lock.txt"
fi
echo "verl $VERL_TAG ($VERL_COMMIT) ready; environment recorded in environment-verl-lock.txt"
