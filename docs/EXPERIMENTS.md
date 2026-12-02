# Experiments

Status: **DONE**. One row per run. Every flag: `configs/` + `outputs/eval/<run>/command.txt` (server).
Summaries: `results/all_runs.csv`, `results/tables.md`. The whole plan as code: `scripts/run_queue.sh`.

All evals: LIBERO-Spatial, 10 tasks × 10 episodes, hard resets, fixed init states, seed 1000 (`configs/eval_protocol_nas*.args`).
All training: from `lerobot/smolvla_base`, dataset `lerobot/libero` @ `a1aaacb…`, 6,000 steps × batch 32, LR 1e-3 → 1e-4 (`configs/train_lora_*.args`).

| ID | Phase | Model | What changed vs its reference | Train seed | n_action_steps | Success (95% CI) | Status | Result file |
|---|---|---|---|---|---|---|---|---|
| E1 | 2 | public checkpoint | reference (paper protocol) | – | 1 | 69% (59.4–77.2) | DONE | `results/eval/public_nas1.json` |
| E2 | 2 | public checkpoint | n_action_steps 1 → 10 | – | 10 | 56% (46.2–65.3) | DONE | `results/eval/public_nas10.json` |
| E3 | 2 | public checkpoint | n_action_steps 1 → 30 | – | 30 | 47% (37.5–56.7) | DONE | `results/eval/public_nas30.json` |
| E4 | 2 | public checkpoint | n_action_steps 1 → 50 | – | 50 | 45% (35.6–54.8) | DONE | `results/eval/public_nas50.json` |
| E5 | 4 | LoRA r64, default placement | **main run** (PEFT-guide defaults, D8) | 1000 | 1 | 45% (35.6–54.8) | DONE | `results/eval/lora_r64_s1000_nas1.json` |
| E6 | 5 | LoRA r8 | rank 64 → 8 | 1000 | 1 | 10% (5.5–17.4) | DONE | `results/eval/lora_r8_s1000_nas1.json` |
| E7 | 5 | LoRA r32 | rank 64 → 32 | 1000 | 1 | 47% (37.5–56.7) | DONE | `results/eval/lora_r32_s1000_nas1.json` |
| E8 | 5 | LoRA attn-only | projections: LoRA → frozen | 1000 | 1 | 43% (33.7–52.8) | DONE | `results/eval/lora_attn_only_s1000_nas1.json` |
| E9 | 5 | LoRA attn + full proj | projections: LoRA → fully trained | 1000 | 1 | 52% (42.3–61.5) | DONE | `results/eval/lora_attn_fullproj_s1000_nas1.json` |
| E10 | 5 | LoRA r64 (main) | training seed 1000 → 2000 | 2000 | 1 | 46% (36.6–55.7) | DONE | `results/eval/lora_r64_s2000_nas1.json` |
| E11 | 5 | LoRA r64 (main) | training seed 1000 → 3000 | 3000 | 1 | 48% (38.5–57.7) | DONE | `results/eval/lora_r64_s3000_nas1.json` |

Smoke/timing runs (not results): `outputs/smoke/` on the server.
