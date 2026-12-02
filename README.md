# LoRA fine-tuning of SmolVLA on LIBERO-Spatial

This project uses SmolVLA (450M), a small vision-language-action (VLA) robot policy, on the LIBERO-Spatial simulated manipulation benchmark. It has three parts:

1. **Reproduction.** Reproduce the published SmolVLA LIBERO-Spatial success rate under the paper's evaluation protocol, and measure how success changes with action-chunk execution length (`n_action_steps`).
2. **LoRA vs full fine-tuning.** Fine-tune `lerobot/smolvla_base` with LoRA and compare it with the fully fine-tuned public checkpoint `HuggingFaceVLA/smolvla_libero` on task success vs. trainable parameters.
3. **Ablations.** Seeded ablations over LoRA rank and adapter placement.

Everything uses LeRobot's built-in `lerobot-train` / `lerobot-eval` with documented flags (lerobot 0.7.0).

## Status
**DONE**: all three deliverables (3rd seed of the main LoRA run pending). Log: [docs/PROGRESS.md](docs/PROGRESS.md).

## Results (LIBERO-Spatial, 100 episodes each, 95% Wilson CI)

| Model | n_action_steps | Success | 95% CI | Trainable params |
|---|---|---|---|---|
| Paper, SmolVLA 0.45B (Table 2) | 1 | 90% | – | – |
| Public fully fine-tuned checkpoint | 1 | **69%** | 59.4–77.2 | 97,451,872 |
| Public fully fine-tuned checkpoint | 10 / 30 / 50 | 56 / 47 / 45% | see tables | 97,451,872 |
| **LoRA r64 (ours, 6k steps)**, seeds 1000 / 2000 | 1 | **45 / 46%** | 35.6–54.8 / 36.6–55.7 | **2,970,624 (3.05%)** |
| LoRA r8 / r32 | 1 | 10 / 47% | 5.5–17.4 / 37.5–56.7 | 371,328 / 1,485,312 |
| LoRA q/v only / q/v + fully trained projections | 1 | 43 / 52% | 33.7–52.8 / 42.3–61.5 | 2,580,480 / 4,215,632 |

Full tables: [results/tables.md](results/tables.md) · write-up: [docs/RESULTS.md](docs/RESULTS.md) · raw: [results/all_runs.csv](results/all_runs.csv)

![chunk sweep](results/plots/chunk_sweep.png)
![LoRA vs full](results/plots/lora_vs_full.png)
![ablations](results/plots/ablations.png)

## Reproduce
```bash
bash env/setup.sh                         # conda env + pinned lerobot
export MUJOCO_GL=egl
POLICY=HuggingFaceVLA/smolvla_libero NAME=public_nas1 bash scripts/eval.sh configs/eval_protocol_nas1.args
bash scripts/run_queue.sh train   # all LoRA runs (in tmux)
bash scripts/run_queue.sh eval    # all evaluations (in another tmux)
python analysis/collect_results.py && python analysis/make_plots.py   # tables + plots
```

## Docs
Start at [docs/00_START_HERE.md](docs/00_START_HERE.md). Decisions: [docs/DECISIONS.md](docs/DECISIONS.md). Results: [docs/RESULTS.md](docs/RESULTS.md).
