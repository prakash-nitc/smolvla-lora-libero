# Progress log

Status key: **DONE** · **PARTIAL** · **PENDING**

| Phase | Status |
|---|---|
| 0 Server check | DONE |
| 1 Setup + smoke test | DONE |
| 2 Reproduction + chunk sweep | DONE |
| 3 Timing + budget | DONE (D9) |
| 4 Main LoRA run | DONE |
| 5 Ablations | DONE |
| 6 Wrap-up | DONE |

---

### 2026-11-26
- Repo scaffolded: `.gitignore`, `env/setup.sh` (lerobot 0.7.0 pinned, D1), `scripts/check_server.sh`, `scripts/eval.sh`, `scripts/train.sh`, Phase 2 eval configs in `configs/`.
- Found the reproduction target: paper Table 2, SmolVLA-0.45B LIBERO-Spatial = 90, protocol 10 trials/task, re-plan every action (D2, D3). Public model card has no LIBERO numbers.
- Chunk sweep set to 1/10/30/50 to match the paper's Table 13 (D4).
- **Next:** run `scripts/check_server.sh` on the GPU server (needs SSH access from Prakash).

### 2026-12-02
- **Phase 0 DONE**: NVIDIA A40 46 GB, shared with another user's jobs; internet OK; no sudo/SLURM/conda; tmux OK.
- **Env DONE**: uv venv, Python 3.12, lerobot 0.7.0, torch 2.14.1+cu126. Needed CUDA-12 builds of torch/torchvision/torchcodec (D6, T2/T5/T6).
- Scope reduced because the interview is close: Phase 2 (n_action_steps 1 & 50 first) → one main LoRA run → ablations only if time. Kept beginner-level by design.
- **Next:** smoke test (1 LIBERO episode + frame, SmolVLA forward pass, 20-step training).
- **Smoke test DONE**: 1 LIBERO episode ran (video saved), SmolVLA forward pass gives a (1, 50, 7) action chunk, 20-step LoRA training ran (loss 2.458 → 1.295, `outputs/smoke/3_train.log`).
- **Budget DONE (D9)**: 1.22 s/step at batch 32 → every LoRA run is 6,000 steps. LoRA rank 64 trains 2,970,624 of 453,016,800 params.
- **Running now** (`scripts/run_queue.sh`): training queue (main run first, then ablations, then extra seeds) and eval queue (reproduction at n_action_steps=1, chunk sweep 50/10/30, then each trained model).
- Problem found and fixed: a repeated `--policy.path` flag is silently ignored by LeRobot, so eval configs now contain only the protocol.
- **Reproduction DONE, did not match:** public checkpoint scores **69.0%** (69/100, Wilson 59.4–77.2%) vs paper 90% (`results/eval/public_nas1.json`). Likely the public checkpoint isn't the paper's exact model (605M, all VLM layers). Write-up in `docs/RESULTS.md`.
- Written: `docs/01_CONCEPTS.md`, `docs/02_ARCHITECTURE.md` (shapes from the real debug run). Chunk sweep and main LoRA run in progress.

### 2026-12-02 (afternoon)
- **All queued runs finished overnight** without failures (`outputs/logs/queue_*.log`). Results in `results/all_runs.csv`, plots in `results/plots/`.
- Chunk sweep: 69 / 56 / 47 / 45% at n_action_steps 1 / 10 / 30 / 50: re-planning every step is clearly best.
- LoRA r64: 45% and 46% (2 seeds) vs public 69%, with 3.05% of the trainable params. Rank 8 collapses to 10%; r32 ≈ r64; placement trend 43 → 45 → 52% but within noise.
- **Running:** 3rd seed of the main run (train + eval). **Next:** INTERVIEW_PREP.md, README results table.
- **3rd seed DONE:** 48% (38.5–57.7). Main LoRA run over 3 seeds: 45 / 46 / 48%, mean 46.3% (`results/tables.md`). All docs, tables and plots updated. **Project complete.**
