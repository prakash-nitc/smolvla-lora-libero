#!/usr/bin/env bash
# The whole experiment plan as two queues that run side by side on the one GPU:
#   lane "train": trains every LoRA run, one after another
#   lane "eval" : evaluates the public checkpoint, then each trained model as soon as it is DONE
# Both lanes skip work that is already finished, so re-running this script after a crash or
# reboot just continues where it stopped (interrupted training resumes from its last checkpoint).
#
# Usage:  bash scripts/run_queue.sh train     (run inside tmux)
#         bash scripts/run_queue.sh eval      (run inside another tmux)
# Budget: decision D9 in docs/DECISIONS.md. Order = priority order from the project plan.
set -uo pipefail
cd "$(dirname "$0")/.."
export STEPS=6000 SAVE=2000
PUBLIC=HuggingFaceVLA/smolvla_libero

# priority order: main run, rank ablation, placement ablation, extra seeds of the main run
TRAIN_RUNS=(
  "train_lora_r64 1000"
  "train_lora_r8 1000"
  "train_lora_r32 1000"
  "train_lora_attn_only 1000"
  "train_lora_attn_fullproj 1000"
  "train_lora_r64 2000"
  "train_lora_r64 3000"
)

log() { echo "[$(date '+%F %T')] $*" | tee -a outputs/logs/queue_$LANE.log; }

train_lane() {
  for item in "${TRAIN_RUNS[@]}"; do
    read -r cfg seed <<<"$item"; name="${cfg}_s${seed}"; dir="outputs/train/$name"
    if [ -f "$dir/DONE" ]; then log "skip $name (DONE)"; continue; fi
    if [ -d "$dir/checkpoints/last" ]; then
      log "resume $name"; SEED=$seed bash scripts/train.sh "configs/$cfg.args" --resume
    else
      rm -rf "$dir"; log "train $name"; SEED=$seed bash scripts/train.sh "configs/$cfg.args"
    fi
    if [ $? -eq 0 ]; then touch "$dir/DONE"; log "DONE $name"; else log "FAILED $name (see outputs/logs/)"; fi
  done
  log "train lane finished"
}

run_eval() {  # $1 = policy, $2 = name, $3 = protocol config
  if [ -f "outputs/eval/$2/eval_info.json" ]; then log "skip eval $2 (done)"; return; fi
  log "eval $2"
  POLICY="$1" NAME="$2" bash scripts/eval.sh "$3" && log "DONE eval $2" || log "FAILED eval $2"
}

eval_lane() {
  # E1 was started by hand before this queue existed (same protocol, old folder name): adopt it.
  if [ -d outputs/eval/eval_public_nas1 ] && [ ! -d outputs/eval/public_nas1 ]; then
    log "waiting for the hand-started E1 (outputs/eval/eval_public_nas1) to finish"
    until grep -q "exit=" outputs/eval/eval_public_nas1/command.txt 2>/dev/null; do sleep 60; done
    mv outputs/eval/eval_public_nas1 outputs/eval/public_nas1 && log "adopted E1 as public_nas1"
  fi
  # Phase 2: public checkpoint. nas1 = paper protocol (reproduction), then the chunk-length sweep.
  for n in 1 50 10 30; do run_eval "$PUBLIC" "public_nas$n" "configs/eval_protocol_nas$n.args"; done
  # Phase 4/5: each trained model with the paper protocol, as soon as its training is DONE
  for item in "${TRAIN_RUNS[@]}"; do
    read -r cfg seed <<<"$item"; name="${cfg}_s${seed}"; dir="outputs/train/$name"
    until [ -f "$dir/DONE" ]; do
      # stop waiting if the train lane has finished without producing this run
      grep -q "train lane finished" outputs/logs/queue_train.log 2>/dev/null && [ ! -f "$dir/DONE" ] && { log "no model for $name, skipping"; continue 2; }
      sleep 60
    done
    run_eval "$dir/checkpoints/last/pretrained_model" "${name#train_}_nas1" configs/eval_protocol_nas1.args
  done
  log "eval lane finished"
}

mkdir -p outputs/logs
LANE="${1:?usage: run_queue.sh train|eval}"
case "$LANE" in
  train) train_lane ;;
  eval)  eval_lane ;;
  *) echo "usage: run_queue.sh train|eval"; exit 1 ;;
esac
