#!/usr/bin/env bash
# Wraps lerobot-train. All flags live in a config file (one flag per line, '#' comments allowed).
# Placeholders __STEPS__, __SAVE__, __SEED__ in the config are filled from env vars STEPS, SAVE, SEED.
# Usage:  STEPS=10000 SEED=1000 bash scripts/train.sh configs/train_lora_r64.args
# Resume: STEPS=10000 SEED=1000 bash scripts/train.sh configs/train_lora_r64.args --resume
# Output: outputs/train/<config-name>_s<seed>/ (lerobot checkpoints) + outputs/logs/train_<name>_<time>.log
set -euo pipefail
CFG="$1"; shift || true
STEPS="${STEPS:?set STEPS}"; SEED="${SEED:-1000}"; SAVE="${SAVE:-1000}"
NAME="$(basename "$CFG" .args)_s${SEED}"
OUT="outputs/train/$NAME"
LOGDIR="outputs/logs"; mkdir -p "$LOGDIR"
export PATH="$HOME/.local/bin:$PATH" MUJOCO_GL="${MUJOCO_GL:-egl}"
[ -n "${VIRTUAL_ENV:-}" ] || source "$HOME/venvs/smolvla/bin/activate"

mapfile -t FLAGS < <(grep -v '^\s*#' "$CFG" | sed '/^\s*$/d' \
  | sed -e "s/__STEPS__/$STEPS/" -e "s/__SAVE__/$SAVE/" -e "s/__SEED__/$SEED/")

if [[ "${1:-}" == "--resume" ]]; then
  shift
  # lerobot resumes from the saved train config of the last checkpoint
  FLAGS=("--config_path=$OUT/checkpoints/last/pretrained_model/train_config.json" "--resume=true" "$@")
else
  FLAGS+=("--output_dir=$OUT" "--job_name=$NAME" "$@")
fi

LOG="$LOGDIR/train_${NAME}_$(date +%Y%m%d_%H%M%S).log"
{ echo "# $(date -Is) $(hostname) git=$(git rev-parse --short HEAD 2>/dev/null)"; printf '%s\n' lerobot-train "${FLAGS[@]}"; } | tee "$LOG"
start=$(date +%s)
lerobot-train "${FLAGS[@]}" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "wall_seconds=$(( $(date +%s) - start )) exit=$rc" | tee -a "$LOG"
exit $rc
