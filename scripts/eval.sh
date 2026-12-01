#!/usr/bin/env bash
# Wraps lerobot-eval. All flags live in a config file (one flag per line, '#' comments allowed).
# The config holds only the evaluation PROTOCOL; the model is passed separately, so every model is
# evaluated with exactly the same flags.
# Usage:  POLICY=<hub id or checkpoint dir> NAME=<run name> bash scripts/eval.sh configs/eval_protocol_nas1.args
#   e.g.  POLICY=HuggingFaceVLA/smolvla_libero NAME=public_nas1 bash scripts/eval.sh configs/eval_protocol_nas1.args
#         POLICY=outputs/train/train_lora_r64_s1000/checkpoints/last/pretrained_model NAME=lora_r64_s1000_nas1 ...
# NOTE: --policy.path must appear exactly once (LeRobot uses the FIRST occurrence; TROUBLESHOOTING T7).
# Output: outputs/eval/<NAME>/ (eval_info.json, videos) + eval.log + command.txt
set -euo pipefail
CFG="$1"; shift || true
POLICY="${POLICY:?set POLICY}"; NAME="${NAME:?set NAME}"
OUT="outputs/eval/$NAME"
mkdir -p "$OUT"
export PATH="$HOME/.local/bin:$PATH" MUJOCO_GL="${MUJOCO_GL:-egl}"
[ -n "${VIRTUAL_ENV:-}" ] || source "$HOME/venvs/smolvla/bin/activate"

mapfile -t FLAGS < <(grep -v '^\s*#' "$CFG" | sed '/^\s*$/d')
FLAGS=("--policy.path=$POLICY" "${FLAGS[@]}" "--output_dir=$OUT" "$@")

{ echo "# $(date -Is) $(hostname) git=$(git rev-parse --short HEAD 2>/dev/null)"; printf '%s\n' lerobot-eval "${FLAGS[@]}"; } > "$OUT/command.txt"
start=$(date +%s)
lerobot-eval "${FLAGS[@]}" 2>&1 | tee "$OUT/eval.log"
rc=${PIPESTATUS[0]}
echo "wall_seconds=$(( $(date +%s) - start )) exit=$rc" | tee -a "$OUT/command.txt"
exit $rc
