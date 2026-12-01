# Decisions

Every non-trivial choice, why it was made, and what we gave up. Newest at the bottom.

---

### D1: Pin lerobot to the PyPI release 0.7.0 (not a git checkout)
- **Options considered:** A) `pip install "lerobot[...]==0.7.0"` from PyPI. B) clone the GitHub repo at a commit and `pip install -e`. C) unpinned latest.
- **Chosen:** A, with extras `smolvla,libero,peft`.
- **Why (plain English):** 0.7.0 was the newest PyPI release on 2026-11-26 (checked against `https://pypi.org/pypi/lerobot/json`) and it ships all three extras we need. A released version is easier to reproduce than a commit hash, and the installed source in `site-packages/lerobot/` is exactly what the docs cite.
- **How I'd say it in an interview:** "I pinned the released LeRobot 0.7.0 so anyone can rebuild the exact environment with one pip command."
- **Tradeoff / what we gave up:** No fixes that landed on `main` after the release; if we hit a bug we can't patch it (by design, no forks).

### D2: Reproduction target = SmolVLA (0.45B) LIBERO-Spatial 90% from the paper, Table 2
- **Options considered:** A) paper Table 2. B) model card of `HuggingFaceVLA/smolvla_libero`. C) LeRobot LIBERO docs.
- **Chosen:** A. The model card and the LeRobot LIBERO docs page report no SmolVLA LIBERO success numbers (checked 2026-11-26), so the paper is the only published target.
- **Why:** We need a published number with a known protocol. The paper (arXiv 2506.01844, Sec 4.1/4.3, Table 2) gives Spatial = 90 for the 0.45B model, evaluated with 10 trials per task.
- **How I'd say it in an interview:** "The only published LIBERO-Spatial number for SmolVLA-450M is 90% in the paper's Table 2, so that's what I reproduced against."
- **Tradeoff:** The public checkpoint may not be the exact model behind Table 2 (different data copy/training run), so a gap could come from the checkpoint, not the evaluation. We'll state this if we see a gap.

### D3: Evaluation protocol (used for every eval in the project)
- **Options considered:** A) paper protocol: 10 episodes/task, re-plan after every action (`n_action_steps=1`). B) LeRobot defaults. C) more episodes per task for tighter CIs.
- **Chosen:** A: `libero_spatial`, 10 tasks × 10 episodes = 100 episodes, `n_action_steps=1`, hard resets, fixed init states, `--eval.batch_size=10` (= episodes per task, as the LeRobot LIBERO docs advise for fair comparisons), fixed `--seed=1000`.
- **Why:** Paper Sec 4.3: "In simulation, we perform inference by sampling new observations and predicting a new action after each executed action" and Sec 4.1: "10 trials per task". The LeRobot LIBERO docs say "Use hard resets when reproducing benchmark results." Using one protocol everywhere means every comparison changes only the model.
- **How I'd say it in an interview:** "Every number uses the paper's protocol: 100 episodes on LIBERO-Spatial, hard resets, fixed init states and seed, re-planning after every action."
- **Tradeoff:** 100 episodes gives wide confidence intervals (a few points of difference won't be significant). The paper doesn't state its seed, so seed-level variation is a known source of mismatch.

### D4: Chunk-length sweep values = 1, 10, 30, 50
- **Options considered:** A) 1, 5, 10, 50. B) 1, 10, 30, 50 (the paper's Table 13 values).
- **Chosen:** B.
- **Why:** The paper's own "action execution steps" ablation (Table 13) uses exactly 1/10/30/50 and reports Spatial = 89/89/76/54. Using the same values lets us put our curve next to theirs. 50 is the full chunk (`chunk_size=50`, paper Sec 4.3).
- **How I'd say it in an interview:** "I swept the same execution lengths the paper ablates, so my curve is directly comparable to their Table 13."
- **Tradeoff:** No point between 10 and 30. Note the paper's Table 13 used a from-scratch ablation model with a frozen VLM (Sec 4.7), not the released checkpoint, so the shape matters more than exact numbers.

### D5: Python environment via `uv` (not conda)
- **Options considered:** A) conda/miniforge in the home folder. B) `uv` (single binary) with a uv-managed Python 3.12 venv. C) system Python.
- **Chosen:** B. The venv is at `~/venvs/smolvla`, created by `env/setup.sh`.
- **Why:** The server has no conda and no sudo, and its system Python is 3.10, but lerobot 0.7.0 needs Python ≥ 3.12 (`outputs/check_server.txt`, PyPI metadata). `uv` installs both Python 3.12 and the packages into the home folder with one command, so no admin rights are needed.
- **How I'd say it in an interview:** "No admin rights on the shared server, so I used uv to get a pinned Python 3.12 environment entirely in my home folder."
- **Tradeoff:** One more tool to know about; conda users would need to translate the setup script.

### D6: PyTorch CUDA 12.6 build instead of the default CUDA 13 build
- **Options considered:** A) default PyPI torch (2.15.0+cu132). B) torch 2.14.1+cu126 from the PyTorch index. C) ask admins to update the driver.
- **Chosen:** B.
- **Why:** The server's NVIDIA driver is 535, which supports CUDA ≤ 12.2. The default PyPI wheel is built for CUDA 13.2 and fails with "The NVIDIA driver on your system is too old" (`outputs/logs/setup.log`). CUDA 12.x builds run on any 12.x driver, and torch 2.14.1 is inside lerobot 0.7.0's allowed range (`torch>=2.7,<2.16`).
- **How I'd say it in an interview:** "The server driver only supports CUDA 12, so I pinned the CUDA 12.6 PyTorch build, which is still within LeRobot's supported range."
- **Tradeoff:** One minor torch version older than the default; no admin action needed.

### D7: Training data = `lerobot/libero` (all 4 suites), pinned to commit `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`
- **Options considered:** A) `lerobot/libero` (MP4 video, 1.9 GB). B) `HuggingFaceVLA/libero` (same data as PNG, ~70 GB). C) only the LIBERO-Spatial episodes.
- **Chosen:** A, all 1,693 episodes (`outputs/smoke/2_forward.log`), with the exact commit SHA saved in `env/dataset_revision.txt`.
- **Why:** The LeRobot LIBERO docs recommend `lerobot/libero`. It is the same demonstrations in a 35× smaller format, and it loaded fine in the smoke test. Training on all four suites with a single multi-task model is what the paper does ("SmolVLA is always trained in a multi-task setting", Sec 4.1) and what the LeRobot PEFT guide example does. Filtering to Spatial-only would be an extra change to explain.
- **How I'd say it in an interview:** "I trained on the standard LeRobot LIBERO dataset, all four suites, pinned to an exact commit, and evaluated on LIBERO-Spatial."
- **Tradeoff:** With a short training budget, only about a quarter of the data is Spatial, so a Spatial-only model might score higher on Spatial. We chose to stay close to the standard recipe.

### D8: Main LoRA configuration = LeRobot PEFT-guide defaults
- **Options considered:** A) the PEFT guide's example (rank 64, alpha 64, LR 1e-3 → 1e-4, batch 32, default SmolVLA target modules). B) tune these ourselves.
- **Chosen:** A (`configs/train_lora_r64.args`).
- **Why:** The guide says LoRA's learning rate "can usually be scaled by a factor of 10 compared to the learning rate used for full fine-tuning (e.g., 1e-4 normal, so 1e-3 using LoRA)". The default targets for SmolVLA (installed source `lerobot/policies/smolvla/modeling_smolvla.py:473-482`) are LoRA on the action expert's `q_proj`/`v_proj` plus LoRA on the 5 state/action projection layers. That trains **2,970,624 of 453,016,800 parameters** (`outputs/smoke/3_train.log`, `num_learnable_params`). Using documented defaults means every choice has a citation.
- **How I'd say it in an interview:** "For the main run I used LeRobot's documented LoRA recipe unchanged, so the only thing being tested is LoRA vs full fine-tuning."
- **Tradeoff:** No hyper-parameter search; a tuned LoRA might do better.
- **Note:** The learning-rate schedule (warm-up + cosine decay) automatically shrinks to fit shorter runs (`lerobot/optim/schedulers.py:145-160`), so short runs still get a complete schedule.

### D9: Run budget: every LoRA run = 6,000 steps × batch 32, seed 1000; evals = 100 episodes
- **Measured speed:** 200 LoRA steps at batch 32 took 1.22 s/step while sharing the GPU (`outputs/logs/train_train_lora_r64_s1000_20261202_023046.log`, `step:200 ... step_s:1.221`), and one 100-episode eval is ~10 batches of ~220 s (`outputs/smoke/4_timing_b10.log`, `eval_s: 221.6` for 10 parallel episodes).
- **Options considered:** A) one long main run (e.g. 20k+ steps) and no ablations. B) the same short budget for every run (main + 2 rank + 2 placement variants), then extra seeds of the main run if time remains. C) paper-length runs (100k steps): impossible in our time.
- **Chosen:** B. 6,000 steps per run (~2 h each); training and evaluation run in two parallel queues (`scripts/run_queue.sh`).
- **Why:** The interview is close, so every deliverable needs at least one real number. Giving all LoRA runs the *same* budget means the rank and placement comparisons change exactly one thing. The main run (rank 64, default placement) doubles as the reference point for both ablations.
- **How I'd say it in an interview:** "With limited GPU time I gave every LoRA run the same 6k-step budget, so ablations are fair to each other, and I'm explicit that this is ~6% of the paper's 100k training steps."
- **Tradeoff:** 6k steps × 32 = 192k samples, under one pass over the 273k-frame dataset; the paper trains 100k steps × 64. Our LoRA numbers are therefore a **short-budget** result and are expected to be below the fully trained checkpoint. Ablations use 1 seed; only the main run gets extra seeds (2000, 3000), and only if time allows.
