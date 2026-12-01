# Results

Status: **PARTIAL**: reproduction DONE; chunk sweep, LoRA and ablations RUNNING. Every number cites its results file.

## Published target (source quotes)

**SmolVLA paper, arXiv 2506.01844, Table 2 (Section 4.5), LIBERO success rate (%):**

| Policy | Spatial | Object | Goal | Long | Avg |
|---|---|---|---|---|---|
| SmolVLA (0.45B) | 90 | 96 | 92 | 71 | 87.3 |

**Protocol, as stated in the paper:**
- Sec 4.1: evaluate "with 10 trials per task", binary success.
- Sec 4.3: action chunk of n = 50; "In simulation, we perform inference by sampling new observations and predicting a new action after each executed action" → `n_action_steps = 1`.
- Sec 4.3: LIBERO fine-tuning "for 100,000 steps with a batch size of 64", training only the action expert with the VLM frozen.
- Seed: **not stated** in the paper.

**Paper's chunk-execution ablation, Table 13 (Sec 4.7)**, LIBERO-Spatial column. Note that this comes from a from-scratch ablation model, not the released checkpoint:

| Action steps executed | 1 | 10 | 30 | 50 |
|---|---|---|---|---|
| Spatial success (%) | 89 | 89 | 76 | 54 |

**Model card `HuggingFaceVLA/smolvla_libero`:** reports no LIBERO success numbers and no training details (checked 2026-11-26).

## Phase 2: Reproduction: DONE (did NOT match the paper)

**Setup:** `HuggingFaceVLA/smolvla_libero` (revision `6721902b…`, `env/dataset_revision.txt`), LIBERO-Spatial,
10 tasks × 10 episodes, hard resets, fixed init states, seed 1000, `n_action_steps=1` (paper protocol, D3).
Command and flags: `outputs/eval/public_nas1/command.txt`; result file: **`results/eval/public_nas1.json`**.

| | Success | 95% Wilson CI | Episodes |
|---|---|---|---|
| **Ours** (public checkpoint, paper protocol) | **69.0%** | 59.4% – 77.2% | 100 |
| Paper, Table 2 (SmolVLA 0.45B) | 90% | not reported | 100 (10 per task) |

**Per task** (`results/eval/public_nas1.json`, `per_task`; task texts in `results/eval/libero_spatial_task_descriptions.json`):

| Task | Instruction (pick up the black bowl … and place it on the plate) | Success |
|---|---|---|
| 0 | between the plate and the ramekin | 6/10 |
| 1 | next to the ramekin | 9/10 |
| 2 | from table center | 7/10 |
| 3 | on the cookie box | 8/10 |
| 4 | in the top drawer of the wooden cabinet | 5/10 |
| 5 | on the ramekin | 3/10 |
| 6 | next to the cookie box | 6/10 |
| 7 | on the stove | 10/10 |
| 8 | next to the plate | 8/10 |
| 9 | on the wooden cabinet | 7/10 |

**Plain verdict:** We did **not** reproduce 90%. Our 69% is 21 points lower, and the paper's 90% lies **outside** our
95% interval (upper end 77.2%), so this is not just bad luck with 100 episodes. The misses are spread over most tasks
(no single broken task), with "bowl on the ramekin" (3/10) and "bowl in the drawer" (5/10) the hardest.

**Likely reasons, most likely first (not yet tested one by one):**
1. **The public checkpoint is not the paper's model.** It has 604,934,176 parameters and keeps *all* VLM layers
   (`num_vlm_layers=0`, which the code treats as "don't cut", `smolvlm_with_expert.py:102`), while the paper's model is
   450M with the first 16 layers (`results/model_summary.json`). Its model card gives no LIBERO results and no training
   details, so we don't know how it was trained or what score its authors measured.
2. **Software/simulator differences.** We use lerobot 0.7.0 with the `hf-libero` simulator package and EGL rendering;
   the paper's evaluation used an earlier code base. Small differences in rendering, image preprocessing or physics can
   hurt a policy trained on slightly different observations.
3. **Unstated protocol details.** The paper does not give its seed or episode step limit (ours: 280 steps, set by
   LeRobot). These usually matter by a few points, not 21.

**What it means for the rest of the project:** we still use this checkpoint as the "fully fine-tuned" reference, but
we compare our LoRA models against **our measured 69%**, under the identical protocol, not against the paper's 90%.
## Phase 2: Chunk-length sweep: PENDING
## Phase 4: LoRA vs full fine-tuning: PENDING
## Phase 5: Ablations: PENDING
## Limitations: PENDING
