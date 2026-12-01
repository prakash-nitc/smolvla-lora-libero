#!/usr/bin/env bash
# Wraps lerobot-eval. All flags live in a config file (one flag per line, '#' comments allowed).
# Usage:  bash scripts/eval.sh configs/eval_public_nas1.args [extra flags...]
#   To evaluate a trained model with the same protocol:
#   NAME=lora_r64_s1000_nas1 bash scripts/eval.sh configs/eval_public_nas1.args \
#        --policy.path=outputs/train/train_lora_r64_s1000/checkpoints/last/pretrained_model
#   (later flags override earlier ones)
# Output: outputs/eval/<NAME or config-name>/ (eval_info.json, videos) + eval.log + command.txt
set -euo pipefail
CFG="$1"; shift || true
NAME="${NAME:-$(basename "$CFG" .args)}"
OUT="outputs/eval/$NAME"
mkdir -p "$OUT"
export PATH="$HOME/.local/bin:$PATH" MUJOCO_GL="${MUJOCO_GL:-egl}"
[ -n "${VIRTUAL_ENV:-}" ] || source "$HOME/venvs/smolvla/bin/activate"

mapfile -t FLAGS < <(grep -v '^\s*#' "$CFG" | sed '/^\s*$/d')
FLAGS+=("--output_dir=$OUT" "$@")

{ echo "# $(date -Is) $(hostname) git=$(git rev-parse --short HEAD 2>/dev/null)"; printf '%s\n' lerobot-eval "${FLAGS[@]}"; } > "$OUT/command.txt"
start=$(date +%s)
lerobot-eval "${FLAGS[@]}" 2>&1 | tee "$OUT/eval.log"
rc=${PIPESTATUS[0]}
echo "wall_seconds=$(( $(date +%s) - start )) exit=$rc" | tee -a "$OUT/command.txt"
exit $rc
