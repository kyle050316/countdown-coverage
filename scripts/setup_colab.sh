#!/usr/bin/env bash
# One-time setup of a fresh Colab GPU VM (no docker there). Mirrors the package set of
# verl v0.6.1's scripts/install_vllm_sglang_mcore.sh (vLLM 0.11.0 + torch 2.8, flash-attn
# 2.8.1 wheel), without SGLang/Megatron, then runs scripts/setup_verl.sh --models.
#
#   bash scripts/setup_colab.sh        # ~15-25 min; writes /content/.countdown_setup_done
#
# Colab's own Python (3.13, torch 2.14, transformers 5) does not fit verl v0.6.1 (numpy<2,
# vLLM 0.11/torch 2.8), so everything goes into a separate Python 3.12 venv made by uv.
# Later shells must `source $VENV/bin/activate` (colab_pipeline.sh does).
set -Eeuo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
MARK=${SETUP_MARK:-/content/.countdown_setup_done}
VENV=${VENV:-/content/venv312}
[ ! -f "$MARK" ] || { echo "setup already done on this VM ($MARK)"; exit 0; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
[ -x "$VENV/bin/python" ] || uv venv --seed -p 3.12 "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python3 --version
PIP=(uv pip install -q)

# ONE resolution for everything: separate installs let a later numpy<2 downgrade break packages
# (e.g. scipy) that an earlier install had pulled in for numpy 2.
"${PIP[@]}" "vllm==0.11.0" "transformers[hf_xet]==4.56.1" "peft==0.17.1" accelerate datasets hf-transfer \
    "numpy<2.0.0" "pyarrow==20.0.0" pandas "tensordict==0.10.0" torchdata "ray[default]==2.49.2" \
    codetiming "hydra-core==1.3.2" pylatexenc wandb dill pybind11 liger-kernel tensorboard \
    huggingface_hub safetensors \
    "nvidia-ml-py>=12.560.30" "fastapi[standard]>=0.115.0" "optree>=0.13.0" "pydantic>=2.9" "grpcio>=1.62.1"

PY=$(python3 -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')
ABI=$(python3 -c 'import torch; print("TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE")')
WHEEL=flash_attn-2.8.1+cu12torch2.8cxx11abi${ABI}-${PY}-${PY}-linux_x86_64.whl
TMP=$(mktemp -d)
wget -nv -P "$TMP" "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.1/$WHEEL"
"${PIP[@]}" "$TMP/$WHEEL"
rm -rf "$TMP"

uv pip check || { echo "dependency conflict in $VENV"; exit 1; }

python3 - <<'EOF'
import numpy, scipy.sparse, pyarrow, pandas, datasets, torch, vllm, flash_attn, transformers, peft, ray, tensordict
import transformers.modeling_utils, peft.tuners.lora  # the modules verl actually imports
print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'pyarrow', pyarrow.__version__, 'pandas', pandas.__version__)
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.get_device_name(0))
print('vllm', vllm.__version__, 'flash_attn', flash_attn.__version__, 'transformers', transformers.__version__,
      'peft', peft.__version__, 'ray', ray.__version__, 'tensordict', tensordict.__version__)
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
EOF

cd "$REPO"
python3 -m unittest test_verl_ext
bash scripts/setup_verl.sh --models
touch "$MARK"
echo "Colab setup complete"
