#!/usr/bin/env bash
# Phase 1 smoke test. Three tiny checks that prove the whole pipeline works before spending GPU hours:
#   (1) LIBERO-Spatial simulator: 1 episode with the public SmolVLA checkpoint, video saved
#   (2) lerobot/smolvla_base: load + one forward pass on a real dataset batch (prints tensor shapes)
#   (3) a 20-step LoRA training job
# Usage: bash scripts/smoke_test.sh            Logs: outputs/smoke/
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH" MUJOCO_GL=egl
source "$HOME/venvs/smolvla/bin/activate"
OUT=outputs/smoke; mkdir -p "$OUT" env

echo "=== (1) one LIBERO-Spatial episode ==="
lerobot-eval \
  --policy.path=HuggingFaceVLA/smolvla_libero \
  --env.type=libero --env.task=libero_spatial --env.task_ids='[0]' \
  --eval.n_episodes=1 --eval.batch_size=1 \
  --seed=1000 --output_dir="$OUT/eval_1ep" 2>&1 | tee "$OUT/1_eval.log" | tail -n 15

echo "=== (2) smolvla_base forward pass + dataset revision ==="
python analysis/smoke_forward.py 2>&1 | tee "$OUT/2_forward.log" | tail -n 40

echo "=== (3) 20-step LoRA training ==="
rm -rf "$OUT/train_20"
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=lerobot/libero \
  --dataset.revision="$(awk '$1=="lerobot/libero"{print $2}' env/dataset_revision.txt)" \
  --policy.input_features=null --policy.output_features=null \
  --policy.push_to_hub=false \
  --peft.method_type=LORA --peft.r=64 --peft.lora_alpha=64 \
  --policy.optimizer_lr=1e-3 --policy.scheduler_decay_lr=1e-4 \
  --steps=20 --batch_size=8 --log_freq=5 --save_freq=20 \
  --env_eval_freq=0 --trackio.enable=false \
  --output_dir="$OUT/train_20" 2>&1 | tee "$OUT/3_train.log" | tail -n 25
