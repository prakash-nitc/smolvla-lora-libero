#!/usr/bin/env bash
# Environment setup. Updated with the exact steps that worked on the server (see docs/TROUBLESHOOTING.md).
# Server has no conda and no sudo, so we use `uv` (single binary, installs into ~/.local) to get
# Python 3.12 and a virtualenv entirely in the home folder. See docs/DECISIONS.md (D5).
# Usage:  bash env/setup.sh
set -euo pipefail

VENV=${VENV:-$HOME/venvs/smolvla}
LEROBOT_VERSION=0.7.0          # pinned (latest PyPI release on 2026-11-26); see D1
PYTHON_VERSION=3.12            # lerobot 0.7.0 requires python >= 3.12

# 1) uv (no sudo needed)
if ! command -v uv >/dev/null && [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

# 2) virtualenv with a uv-managed Python 3.12
uv venv "$VENV" --python "$PYTHON_VERSION"
source "$VENV/bin/activate"

# 3) lerobot with the three extras we need, pinned
uv pip install "lerobot[smolvla,libero,peft]==${LEROBOT_VERSION}"

# 4) swap torch for a CUDA 12 build. The default PyPI torch is built for CUDA 13, which needs a
#    newer NVIDIA driver than the server has (535 = CUDA 12.2). cu126 wheels run on any 12.x driver.
#    (see docs/TROUBLESHOOTING.md)
#    All three torch-family packages must be swapped together: torchvision and torchcodec from PyPI are
#    built for the CUDA-13 torch and fail to load otherwise (T2, T5, T6 in TROUBLESHOOTING.md).
export UV_HTTP_TIMEOUT=900
uv pip install "torch==2.14.1" "torchvision==0.29.1" "torchcodec==0.17.0+cu126" \
  --index-url https://download.pytorch.org/whl/cu126
python -c "from torchcodec.decoders import VideoDecoder; import peft; print('torchcodec + peft import OK')"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('torch', torch.__version__, 'on', torch.cuda.get_device_name(0))"

# 5) record versions
bash "$(dirname "$0")/record_versions.sh"
echo "Setup done. Activate with: source $VENV/bin/activate ; export MUJOCO_GL=egl"
