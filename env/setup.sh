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

# 4) record versions
bash "$(dirname "$0")/record_versions.sh"
echo "Setup done. Activate with: source $VENV/bin/activate ; export MUJOCO_GL=egl"
