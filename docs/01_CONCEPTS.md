# 01 · Concepts in plain language

Status: **DONE** (concepts) · project numbers are filled in from results files as they land.

Each concept: **In one line** → **Analogy** → **How it works** → **Where it shows up in our project** → **Likely follow-ups**.
Code references are to the installed `lerobot 0.7.0`; paper references are to SmolVLA, arXiv 2506.01844.

---

## 1. Imitation learning (behavior cloning) and compounding error

**In one line:** We train the robot policy like a supervised model: copy what a human demonstrator did in the same situation.

**Analogy:** Learning to drive by watching dashcam videos of a good driver and copying the steering for each frame.

**How it works:** The dataset is (observation → action) pairs from human demos. We minimise the difference between
the policy's action and the demo's action. **Compounding error:** at test time small mistakes move the robot into
states the demos never showed ("off the road"), where the policy is worse, so it makes bigger mistakes, and so on.
Errors snowball over a long episode.

**In our project:** `lerobot/libero` has 1,693 human demonstration episodes (`outputs/smoke/2_forward.log`). SmolVLA is
trained by behavior cloning on them; success is measured by actually running the policy in the simulator.

**Follow-ups:**
- *Why not reinforcement learning?* BC is simple, stable and needs no reward design; LIBERO provides demos. RL could fix compounding error but is far more expensive.
- *How do you reduce compounding error?* Predict action **chunks** (fewer decisions → fewer chances to drift), more/diverse demos, or re-plan often with fresh observations.

## 2. LIBERO

**In one line:** A simulated robot-arm benchmark of household manipulation tasks, scored by success rate.

**Analogy:** A driving test with a fixed set of courses; you pass or fail each attempt.

**How it works:** 4 suites × 10 tasks: **Spatial** (same objects, different layouts: "put the bowl *left of* the plate"),
Object, Goal, Long. Each attempt ends in binary success/failure; success rate = successes / attempts.
- **Observation:** 2 cameras (agent view `image` and wrist `image2`, 3×256×256 each) + **8-D robot state**.
- **Action:** **7-D** = 6-D change of the end-effector (x, y, z, roll, pitch, yaw) + 1 gripper open/close.
- Each episode has a step limit (280 steps for Spatial in our runs, `outputs/smoke/4_timing_b10.log`).

**In our project:** We evaluate only on **LIBERO-Spatial**: 10 tasks × 10 episodes = 100 episodes per evaluation (D3).

**Follow-ups:**
- *Why Spatial?* It's the suite the project targets; it tests whether the model grounds spatial language ("left of", "between") in what it sees.
- *What are init states / hard resets?* LIBERO ships fixed starting layouts per task; using them and fully resetting the simulator makes runs comparable and reproducible.

## 3. What a VLA is: action tokens vs a continuous action expert

**In one line:** A Vision-Language-Action model is a VLM extended to output robot actions from images + an instruction.

**Analogy:** A person who can describe a photo (VLM) is taught to also *do* the task in the photo.

**How it works:** Two families:
- **Action tokens** (RT-2, OpenVLA): turn each action number into one of 256 bins and let the language model "write" actions as tokens. Simple, but coarse and slow (one token per number).
- **Continuous action expert** (π0, SmolVLA): a separate small network produces real-valued actions, usually a whole chunk at once, using flow matching or diffusion. Smoother, faster, more precise.

**In our project:** SmolVLA is the second type: frozen VLM + a trained ~100M-parameter action expert (`results/model_summary.json`).

**Follow-ups:**
- *Why reuse a VLM?* It already understands images and language from internet-scale pretraining; robot data is scarce.
- *Why freeze it?* Cheaper, and it keeps that general knowledge from being damaged by a small robot dataset.

## 4. SmolVLA architecture (checked against the code)

**In one line:** A small VLM (SmolVLM2, first 16 layers) reads cameras + text + state, and an action expert attends to it and outputs 50 future actions.

**Analogy:** Seeing/reading brain (frozen) + hands brain (trained) that keeps asking the first brain what it saw.

**How it works:** See `02_ARCHITECTURE.md` for the diagram and code lines. Key facts:
- VLM = SmolVLM2-500M, cut to the first 16 layers ("layer skipping", paper Sec 3.1; code `smolvlm_with_expert.py:102-105`).
- 64 visual tokens per image (paper Sec 3.1); robot state → 1 token via `state_proj`.
- Action expert: same number of layers, 0.75× width, alternating cross-attention (to the VLM) and self-attention (among action tokens).
- Output: chunk of 50 actions (`chunk_size=50`), shape (1, 50, 7) in our debug run.

**Follow-ups:**
- *Why only half the VLM layers?* The paper found middle-layer features good enough and it halves compute (paper Table 8: N=16 is a cost/accuracy tradeoff, not the best row).
- *What does the state token do?* Tells the model where the arm currently is, which the cameras alone may not show precisely.

## 5. Flow matching

**In one line:** The action expert learns to turn random noise into the correct action chunk in a few small steps.

**Analogy:** Sculpting: start from a random lump of clay (noise) and, in 10 small pushes, shape it into the right pose. The model learns which direction to push from any intermediate lump.

**How it works:**
- Training: take the true action chunk A and noise ε, mix them at a random level t: `x_t = t·ε + (1−t)·A`.
  The model predicts the "velocity" pointing from the mix back towards A (target `u = ε − A`); loss = MSE
  (`modeling_smolvla.py:741-773`; t is drawn from a Beta distribution, `:601-602`).
- Inference: start from pure noise and take **10 Euler steps** along the predicted velocity (`num_steps=10`, `:800-826`).
  The VLM part runs once and is cached; only the expert runs 10 times.

**In our project:** Training loss in our logs is this flow-matching MSE (e.g. 2.458 → 1.295 over the 20-step smoke run, `outputs/smoke/3_train.log`).

**Follow-ups:**
- *Why not just regress the action directly (MSE)?* Demos are multi-modal (go left or right around an obstacle); plain regression averages them into a bad middle action. Flow matching can represent multiple modes. The paper's ablation: flow matching 80.25 vs regression 75.25 average success (Table 10).
- *Flow matching vs diffusion?* Same family; flow matching learns a straight-line path from noise to data, so it needs fewer steps.

## 6. Action chunking and `n_action_steps`

**In one line:** The model predicts 50 future actions at once; `n_action_steps` is how many of them we execute before looking again and re-planning.

**Analogy:** Planning the next 50 metres of a drive, then deciding how far to drive before checking the road again: every metre (`n=1`) or the full 50 metres blindfolded (`n=50`).

**How it works:** In code, the policy keeps a queue; when it's empty it predicts a new chunk and keeps the first
`n_action_steps` actions, then pops one per simulator step (`modeling_smolvla.py:174-175, 270-285`).
- Small `n` → re-plans with fresh camera images often → can correct mistakes (**closed loop**), but costs one model call per step.
- Large `n` → fewer model calls, smoother motion, but acts "blind" for longer → can't react (**open loop**).
- The paper evaluates in simulation with `n=1` (Sec 4.3) and its ablation (Table 13) shows Spatial success 89 / 89 / 76 / 54 for 1 / 10 / 30 / 50 executed steps.
- **Gotcha we found:** LeRobot's default for `smolvla_base` is `n_action_steps=50`, while the LIBERO checkpoint's config uses 1 (`results/model_summary.json`). Using the wrong one silently changes the protocol.

**In our project:** Our chunk-length sweep evaluated the public checkpoint at 1, 10, 30, 50 (D4): **69 / 56 / 47 / 45%** success (`results/tables.md`). Re-planning every step is clearly better than executing 30 or 50 steps blind; 1 vs 10 is within noise. The n=1 eval took 41.9 min vs 8.9 min at n=50: that's the compute price of closed-loop control.

**Follow-ups:**
- *Then why predict 50 if you only use 1?* Training on chunks still helps: smoother, more consistent actions, and the same model can be deployed with larger `n` on real robots where compute/latency matters.
- *What's asynchronous inference?* The paper's real-robot trick: predict the next chunk while still executing the current one, to avoid pauses.

## 7. LoRA

**In one line:** Instead of updating a big weight matrix W, freeze it and learn a small low-rank correction: `W' = W + (α/r)·B·A`.

**Analogy:** Instead of rewriting a textbook, you add a few sticky notes in the margins; the book stays the same, the notes adapt it.

**How it works:**
- W is d×k. A is r×k, B is d×r with small rank r (e.g. 8, 32, 64). Only A and B are trained: r·(d+k) numbers instead of d·k.
- B starts at zero, so at step 0 the model is exactly the base model.
- **α (lora_alpha)** scales the update; LeRobot computes `scaling = lora_alpha / r`. We set α = r, so scaling = 1 (`configs/train_lora_*.args`).
- **Target modules** = which layers get LoRA. SmolVLA's default (`modeling_smolvla.py:473-482`): the action expert's `q_proj` and `v_proj`, plus the 5 small projection layers (`state_proj`, `action_in_proj`, `action_out_proj`, `action_time_mlp_in/out`).
- **Fully trained modules** (`--peft.full_training_modules`) = layers trained normally (no LoRA), saved alongside the adapter. Useful for small, task-specific layers like the state/action projections.
- **Why a higher learning rate?** The update is a small product B·A starting from zero; with fewer parameters each needs to move more. The LeRobot PEFT guide recommends ~10× the full fine-tuning LR (1e-4 → 1e-3).

**In our project:** Rank 64 with default targets trains **2,970,624** parameters out of 453,016,800 (`results/all_runs.csv`). Ablations: rank 8 → 10% (too small), 32 → 47%, 64 → 45%; placement frozen / LoRA / fully trained projections → 43 / 45 / 52% (trend, within noise).

**Follow-ups:**
- *Why does low rank work?* Fine-tuning updates tend to be low-dimensional: adapting to a new task needs a few new "directions", not a whole new matrix.
- *Can you merge LoRA into W?* Yes, `W + (α/r)·BA` can be precomputed, so there's no inference cost.

## 8. Full fine-tuning vs LoRA

**In one line:** Full fine-tuning updates all trainable weights (best quality, most memory); LoRA updates a tiny fraction (cheaper, smaller checkpoints, slightly lower quality, sometimes equal).

**Analogy:** Renovating the whole house vs. rearranging the furniture.

**How it works:** Cost differences: optimizer state (Adam keeps 2 extra numbers per trained parameter), gradient memory,
and checkpoint size (LoRA saves only the adapter). Compute per step is similar because the forward/backward pass still runs
through the whole network.

**In our project:** The public checkpoint trains ~97M parameters (`results/model_summary.json`); our LoRA run trains ~3M.
Result: LoRA **45% / 46% / 48%** (3 seeds, mean 46.3%) vs **69%** for the public model, with 3.05% of its trainable parameters and ~1.5 GPU-hours (`results/tables.md`). Unfair differences: the public model is bigger and trained much longer.

**Follow-ups:**
- *Why did LoRA training still take ~1.2 s/step?* Because the forward and backward pass still go through the whole 450M network; LoRA saves memory, not much compute.
- *When would you choose full fine-tuning?* When the new domain is far from pretraining and you have the data and compute.

## 9. Evaluation statistics

**In one line:** Success rate is a proportion from a small number of trials, so it comes with a confidence interval; two models differ "for real" only if their intervals don't overlap (our simple rule).

**Analogy:** A basketball player who makes 9 of 10 shots isn't proven better than one who makes 8 of 10.

**How it works:**
- 100 episodes → success rate p̂ = successes/100.
- **Wilson 95% interval**: a confidence interval for a proportion that behaves well near 0% and 100% (unlike the simple ±1.96·√(p(1−p)/n)). `lerobot-eval` reports it as `pc_success_ci95`.
- Example from our run: 69/100 successes gives a Wilson interval of 59.4%–77.2% (`results/eval/public_nas1.json`). That's about 18 points wide, so small differences between models are noise.
- **Seeds** change the random parts (noise in flow matching, training data order). Averaging over seeds shows how stable a result is.

**In our project:** Every evaluation reports success with its Wilson CI. Real differences we found: LoRA vs full fine-tune, rank 8 vs higher ranks, n=1 vs n≥30. Not demonstrated: n=1 vs n=10, r32 vs r64, the placement variants (`docs/RESULTS.md`).

**Follow-ups:**
- *Is non-overlap a proper test?* It's conservative (a simple rule). A proper test would be a two-proportion test or a paired test over the same init states.
- *How many episodes would you need for a 3-point difference?* Many hundreds per model; that's why the paper's single-run numbers should also be read with caution.

## 10. Reproducibility

**In one line:** Anyone should be able to get the same numbers from our repo: pinned versions, pinned data, fixed seeds, every flag in a config file.

**How it works in our project:**
- `env/setup.sh` + `env/versions.txt`: exact package versions (lerobot 0.7.0, torch 2.14.1+cu126, …).
- `env/dataset_revision.txt`: exact commit of the dataset and both checkpoints.
- `configs/*.args`: every flag of every run; `scripts/run_queue.sh`: the whole plan in order.
- Seeds fixed (`--seed`), LIBERO fixed init states + hard resets.
- Caveat: GPU math isn't perfectly deterministic and the GPU was shared, so repeated runs can differ slightly.

**Follow-ups:**
- *Why pin the dataset revision?* Hub datasets can be updated; a silent change would make numbers incomparable.

## 11. Bridge to Miko's JD ("how I'd approach it")

**Two robots with different action sizes.**
- Pad every robot's state/action vector to a fixed maximum and mask the unused part in the loss. SmolVLA already does this: state/action padded to 32 (`configuration_smolvla.py:41-42`), loss masked to the real action size (`modeling_smolvla.py:325`).
- Add an **embodiment token** (e.g. "robot A" / "robot B") so the model knows which body it controls.
- Or give each robot its own small **output head** (separate `action_out_proj`), sharing the VLM and expert.
- With LoRA: one shared base + one small adapter per robot is a cheap way to specialise.

**World models and VLAs.**
- A **world model** predicts *what will happen next* (future frames/states) given an action. A **VLA** predicts *what to do*.
- They connect: a world model can be used to imagine outcomes and pick/check actions (planning), to generate synthetic training data, or as an auxiliary training objective that teaches the VLA about physics.

**Mixing public and internal data.**
- Start from a model pretrained on public data (like `smolvla_base`), fine-tune on internal data; control the mix with sampling weights per dataset; keep a held-out internal eval set; standardise camera names/state formats (LeRobot's `--rename_map` handles camera naming).
