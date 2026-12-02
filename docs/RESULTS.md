# Results

Status: **DONE**. Every number cites its results file.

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

---

## How to read every comparison below

Each success rate comes from 100 episodes and has a **95% Wilson interval** (from `lerobot-eval`).
Our simple rule: if two intervals **don't overlap**, the difference is **real**; if they overlap, it is
**not demonstrated** (it might be real, but 100 episodes can't tell). All numbers below are in
`results/all_runs.csv` and `results/tables.md`, regenerated with:

```bash
python analysis/collect_results.py && python analysis/make_plots.py
```

---

## Phase 2: Chunk-length sweep: DONE

Same public checkpoint, same protocol, only `n_action_steps` changes.

![chunk sweep](../results/plots/chunk_sweep.png)

| `n_action_steps` | Success | 95% CI | Paper Table 13 (Spatial) | Eval time (min) | File |
|---|---|---|---|---|---|
| 1 (paper protocol) | **69%** | 59.4–77.2 | 89% | 41.9 | `results/eval/public_nas1.json` |
| 10 | 56% | 46.2–65.3 | 89% | 11.5 | `results/eval/public_nas10.json` |
| 30 | 47% | 37.5–56.7 | 76% | 9.3 | `results/eval/public_nas30.json` |
| 50 (full chunk) | 45% | 35.6–54.8 | 54% | 8.9 | `results/eval/public_nas50.json` |

**Findings:**
- **Re-planning more often helps.** Success falls steadily as the robot executes more of each chunk "blind": 69 → 56 → 47 → 45%.
- **Real or noise?** n=1 vs n=30 and n=1 vs n=50: **real** (n=1's interval starts at 59.4, above the other two's upper ends 56.7 and 54.8).
  n=1 vs n=10: **not demonstrated** (59.4–77.2 overlaps 46.2–65.3). n=10 vs 30 vs 50: not demonstrated.
- **Same shape as the paper**, lower level: the paper's ablation model also drops as n grows (89 → 89 → 76 → 54), though it stays flat from 1 to 10 where ours already drops.
- **The trade-off is compute.** n=1 calls the model at every step; n=50 calls it once per 50 steps. That's why the n=1 eval took 41.9 min and the n=50 eval 8.9 min (`results/all_runs.csv`, `eval_wall_minutes`; the GPU was shared, so treat times as rough).
- **Why it matters in practice:** LeRobot's default for `smolvla_base` is `n_action_steps=50` (`results/model_summary.json`). Evaluating with the default instead of the paper's setting would have cost ~24 points on this benchmark.

---

## Phase 4: LoRA vs full fine-tuning: DONE

![LoRA vs full](../results/plots/lora_vs_full.png)

| Model | Success (n=1) | 95% CI | Trainable params | % of public's trainable | Training | File |
|---|---|---|---|---|---|---|
| **Public full fine-tune** (`HuggingFaceVLA/smolvla_libero`) | **69%** | 59.4–77.2 | 97,451,872 | 100% | not published | `results/eval/public_nas1.json` |
| **Our LoRA r64** (default placement), seed 1000 | **45%** | 35.6–54.8 | 2,970,624 | 3.05% | 6,000 steps × 32, 1.53 GPU-h | `results/eval/lora_r64_s1000_nas1.json` |
| Our LoRA r64, seed 2000 | 46% | 36.6–55.7 | 2,970,624 | 3.05% | 6,000 steps × 32, 1.49 GPU-h | `results/eval/lora_r64_s2000_nas1.json` |
| Our LoRA r64, seed 3000 | 48% | 38.5–57.7 | 2,970,624 | 3.05% | 6,000 steps × 32, 1.67 GPU-h | `results/eval/lora_r64_s3000_nas1.json` |

(Trainable params from the training logs, `num_learnable_params`; public model's from `results/model_summary.json`.
"Total params" of our LoRA model: 453,016,800.)

**Findings:**
- **The gap is real:** LoRA 45% (35.6–54.8) vs full fine-tune 69% (59.4–77.2): the intervals don't overlap.
- **But LoRA got about two-thirds of the way** (45 / 69 ≈ 0.65) while training **~33× fewer parameters** (2.97M vs 97.5M) for **~1.5 GPU-hours**.
- **Seeds agree:** seed 1000 → 45%, seed 2000 → 46%, seed 3000 → 48% (mean 46.3%), so the LoRA result is stable, not a lucky run.
  Even the best seed's interval (38.5–57.7) stays below the public model's (59.4–77.2), so the gap holds for every seed.

**Unfair differences (read these before quoting the gap):**
1. **Training length.** Our LoRA saw 6,000 × 32 = 192,000 samples, under one pass over the 273,465-frame dataset. The paper's
   LIBERO recipe is 100,000 steps × batch 64 (Sec 4.3), i.e. 6.4M samples. The public checkpoint's own training is
   unpublished, but it is very likely far longer than ours.
2. **Model size.** The public checkpoint is bigger (604,934,176 params, all VLM layers) than our base (450M, 16 VLM layers).
3. **Starting point.** It's not known whether the public checkpoint started from `smolvla_base`; ours did.

So this is **"cheap and short" vs "expensive and long"**, not a like-for-like race. The fair statement is: *with ~3% of the
trainable parameters and ~1.5 GPU-hours, LoRA reached 45%, vs 69% for the fully fine-tuned public checkpoint.*

---

## Phase 5: Ablations: DONE (1 seed each, 6k steps, as decided in D9)

![ablations](../results/plots/ablations.png)

Every ablation run is identical to the main run (rank 64, default placement, seed 1000) except for **one** setting.

### Rank (placement = default)

| Rank | Trainable params | Success | 95% CI | Final train loss | File |
|---|---|---|---|---|---|
| 8 | 371,328 | **10%** | 5.5–17.4 | 0.488 | `results/eval/lora_r8_s1000_nas1.json` |
| 32 | 1,485,312 | 47% | 37.5–56.7 | 0.448 | `results/eval/lora_r32_s1000_nas1.json` |
| 64 (main) | 2,970,624 | 45% | 35.6–54.8 | 0.437 | `results/eval/lora_r64_s1000_nas1.json` |

(Final train loss = last logged training loss at step 6,000, `results/all_runs.csv`.)

- **r8 vs r32 / r64: real.** r8's interval (5.5–17.4) is far below the others. Rank 8 was too small for this job.
  Its training loss also ended highest (0.488), so it fit the demonstrations worse, not just generalised worse.
- **r32 vs r64: not demonstrated** (47% vs 45%, heavily overlapping). Doubling the rank past 32 bought nothing measurable within this budget.
- **Likely reason r8 fails (hypothesis, not tested):** by default LoRA also adapts the small input/output layers
  (`state_proj`, `action_in_proj`, `action_out_proj`, …). The base model was pretrained on different robots (SO-100 arms
  with 6-D actions and 3 cameras, `results/model_summary.json`), so these layers must change a lot to produce LIBERO's 7-D end-effector actions,
  and a rank-8 correction is too narrow for that.

### Placement (rank = 64)

| Placement | Trainable params | Success | 95% CI | File |
|---|---|---|---|---|
| (a) LoRA on expert attention q/v **only** | 2,580,480 | 43% | 33.7–52.8 | `results/eval/lora_attn_only_s1000_nas1.json` |
| default: LoRA on q/v **+ LoRA** on the 5 projections | 2,970,624 | 45% | 35.6–54.8 | `results/eval/lora_r64_s1000_nas1.json` |
| (b) LoRA on q/v **+ fully trained** projections | 4,215,632 | 52% | 42.3–61.5 | `results/eval/lora_attn_fullproj_s1000_nas1.json` |

- **Direction:** the more freedom the input/output projections get, the higher the score (43 → 45 → 52%). That fits the
  hypothesis above (these layers need to change most when moving to a new robot).
- **Real or noise? Not demonstrated.** All three intervals overlap, so with 100 episodes and one seed we cannot claim
  (b) is better. It would need more seeds/episodes to confirm.

---

## Limitations (honest list)

1. **Reproduction gap:** 69% vs the paper's 90%, likely because the public checkpoint is not the paper's exact model (see above).
2. **Short training:** every LoRA run is 6,000 steps (~3% of the paper's sample budget), so absolute LoRA numbers are low-budget numbers.
3. **One seed for ablations**, three for the main run. Ablation conclusions rest on single runs.
4. **100 episodes per eval** → wide intervals (~18–20 points for mid-range success rates); only large differences can be shown.
5. **Shared GPU:** timings (GPU-hours, eval minutes) were measured while another user's jobs ran; they're rough.
6. **Simple significance rule:** "non-overlapping 95% intervals" is conservative; a proper two-proportion test could detect smaller differences.
