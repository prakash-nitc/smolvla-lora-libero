# Progress log

Status key: **DONE** · **PARTIAL** · **PENDING**

| Phase | Status |
|---|---|
| 0 Server check | DONE |
| 1 Setup + smoke test | PARTIAL (env done; smoke test next) |
| 2 Reproduction + chunk sweep | PENDING (protocol + configs drafted) |
| 3 Timing + budget | PENDING |
| 4 Main LoRA run | PENDING |
| 5 Ablations | PENDING |
| 6 Wrap-up | PENDING |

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
