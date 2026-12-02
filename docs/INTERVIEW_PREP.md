# Interview prep

Status: **DONE** (3rd seed of the main LoRA run PENDING; numbers below use the 2 finished seeds).
Every number here is in `results/all_runs.csv` / `results/tables.md` / `docs/RESULTS.md`.

---

## 1. 30-second pitch (say it in your own words)

> "I wanted to understand how a small vision-language-action model actually behaves, so I took SmolVLA, a 450-million-parameter
> open VLA, and evaluated it on LIBERO-Spatial, a simulated robot-arm benchmark, with the paper's protocol.
> The public fine-tuned checkpoint scored 69%, not the paper's 90%, and I traced that to the public checkpoint being a
> different, larger model. I also showed that re-planning after every action matters a lot: success drops from 69% to 45%
> if the robot executes its whole 50-step action chunk blind.
> Then I fine-tuned the base model with LoRA, training about 3 million parameters instead of roughly 100 million. In 1.5 GPU-hours it
> reached 45%, consistent across seeds. My ablations showed rank 8 is too small (10%), rank 32 is as good as 64, and
> letting the input/output projections train fully trends best, though that last one is within noise."

## 2. Two-minute walkthrough

1. **Goal.** "Three questions: can I reproduce the published number? How cheap can fine-tuning be with LoRA? Which LoRA settings matter?"
2. **Model.** "SmolVLA has a frozen vision-language model, SmolVLM2 cut to its first 16 layers, that reads two camera images,
   the instruction and the robot state. A ~100M-parameter action expert attends to it and generates 50 future actions with flow
   matching: it starts from noise and refines it in 10 steps. Each action is 7 numbers: hand movement and gripper."
3. **Benchmark.** "LIBERO-Spatial: 10 tasks, all 'pick up the black bowl at position X and place it on the plate'. I run 10 episodes per task,
   100 total, with fixed initial states, and report success with 95% Wilson confidence intervals."
4. **Reproduction.** "The paper says 90%. The public checkpoint gave 69%, interval 59–77, so the gap is real. The checkpoint
   has 605M parameters and keeps all VLM layers, so it isn't the paper's 450M model, and its card reports no LIBERO numbers."
5. **Chunking.** "The model predicts 50 actions but the paper re-plans after every one. I swept that: 69, 56, 47, 45% for
   1, 10, 30, 50 executed actions. Closed-loop re-planning really helps, and LeRobot's default of 50 would have hidden that."
6. **LoRA.** "From the base model, LoRA rank 64 trains 2.97M parameters, about 3% of what full fine-tuning trains. With 6,000 steps,
   about 1.5 GPU-hours, it got 45% and 46% on two seeds. That's lower than 69%, but the public model trained far longer and is bigger."
7. **Ablations.** "Rank 8 collapsed to 10%, a real drop. Rank 32 matched 64. For placement, frozen projections 43%, LoRA projections 45%,
   fully trained projections 52%: the trend makes sense, but the intervals overlap, so I don't claim it."
8. **What I'd do next.** "Train longer, add seeds and episodes to confirm the placement trend, and check the reproduction gap
   by evaluating a checkpoint trained with the exact paper recipe."

---

## 3. Resume-bullet defense

Your resume has three bullets about this project. Here are versions with the real numbers, plus how to defend each.

### Bullet 1: Reproduction + action chunking
> *Reproduced SmolVLA (450M) on LIBERO-Spatial under the paper's protocol (100 episodes, Wilson 95% CIs), diagnosed a
> 69% vs 90% gap (public checkpoint differs from the paper model), and showed success falls from 69% to 45% as action-chunk
> execution grows from 1 to 50 steps.*

- **What we did:** 4 evals of `HuggingFaceVLA/smolvla_libero` with `lerobot-eval`, same protocol, only `n_action_steps` changed.
- **Numbers:** 69% (59.4–77.2) at n=1; 56 / 47 / 45% at n=10 / 30 / 50 (`results/tables.md`).
- **Honest status:** the reproduction *did not match*. I state that and give the evidence (605M params, all VLM layers, no published LIBERO results).
- **Next:** evaluate a checkpoint trained with the exact paper recipe; more seeds.

### Bullet 2: LoRA vs full fine-tuning
> *Fine-tuned SmolVLA from its base checkpoint with LoRA (2.97M trainable parameters, ~3% of full fine-tuning) using
> LeRobot's PEFT integration; reached 45–46% success across seeds in ~1.5 GPU-hours vs 69% for the fully fine-tuned checkpoint.*

- **Numbers:** 2,970,624 trainable vs 97,451,872 (3.05%); 45% (seed 1000), 46% (seed 2000); 6,000 steps × 32; 1.53 / 1.49 GPU-h.
- **Honest status:** the gap to 69% is real (intervals don't overlap), but the comparison is unequal: our run is short (~3% of the paper's sample budget) and the public model is bigger.
- **Next:** train LoRA longer (e.g. 30k+ steps) to see how much of the gap closes.

### Bullet 3: Ablations
> *Ran seeded, config-tracked ablations over LoRA rank (8/32/64) and adapter placement: rank 8 collapsed to 10% while
> 32 ≈ 64; fully training the state/action projections trended best (52% vs 43–45%) but within confidence intervals.*

- **Numbers:** r8 10% (5.5–17.4), r32 47%, r64 45%; placement 43 / 45 / 52%.
- **Honest status:** one seed per ablation; only the rank-8 drop is statistically clear.
- **Next:** 3 seeds × more episodes for the placement variants.

---

## 4. Numbers to remember

| What | Number | Source |
|---|---|---|
| Paper, SmolVLA 0.45B, LIBERO-Spatial | 90% | paper Table 2 |
| **Our reproduction (public checkpoint, n=1)** | **69%** (59.4–77.2) | `results/eval/public_nas1.json` |
| Chunk sweep n = 1 / 10 / 30 / 50 | 69 / 56 / 47 / 45% | `results/tables.md` |
| Paper Table 13 (Spatial) at the same n | 89 / 89 / 76 / 54% | paper |
| smolvla_base total params | 450,046,176 | `results/model_summary.json` |
| Public checkpoint total params | 604,934,176 | `results/model_summary.json` |
| Trained in normal (full) fine-tuning | ~97.5M (action expert; VLM frozen) | `results/model_summary.json` |
| **LoRA r64 trainable** | **2,970,624 (3.05%)** | `results/all_runs.csv` |
| **LoRA r64 success** | **45%, 46%** (seeds 1000, 2000) | `results/tables.md` |
| LoRA budget | 6,000 steps × 32, ~1.5 GPU-h each | `results/all_runs.csv` |
| Rank 8 / 32 / 64 | 10 / 47 / 45% | `results/tables.md` |
| Placement: q/v only / default / fully trained proj. | 43 / 45 / 52% | `results/tables.md` |
| Chunk size, flow-matching steps, VLM layers | 50, 10, 16 | `results/model_summary.json` |
| Inputs | 2 cameras 256×256, 8-D state, 7-D action | `outputs/smoke/2_forward.log` |

---

## 5. Question bank

### Basics (simple questions; don't get caught on these)

**Q:** What data did you train on?
<details><summary>Answer</summary>`lerobot/libero`: 1,693 human demonstrations covering all four LIBERO suites, pinned to one exact dataset version. Each frame has two camera images, the 8-D robot state, the instruction, and the 7-D action the human took.</details>

**Q:** What happens in one training step?
<details><summary>Answer</summary>Take 32 random frames with their next 50 actions, mix those actions with noise, have the model predict how to remove the noise given the images, state and instruction, compute the squared error, and update only the LoRA weights.</details>

**Q:** What does your training loss mean?
<details><summary>Answer</summary>It's the flow-matching error: how wrong the model's "denoising direction" is, as a mean squared error. Lower means it imitates the demonstrations better. The main run ended at 0.437; rank 8 ended highest at 0.488, matching its poor success.</details>

**Q:** How does the simulator decide success?
<details><summary>Answer</summary>Each LIBERO task has a goal check (e.g. "the bowl is on the plate"). An episode succeeds if that check passes within the step limit (280 steps for Spatial in our runs). Success is binary.</details>

**Q:** What is the difference between `smolvla_base` and `smolvla_libero`?
<details><summary>Answer</summary>`smolvla_base` is pretrained on community data from SO-100 robot arms (3 cameras, 6-D state/actions); it isn't trained on LIBERO, so it must be fine-tuned first. `smolvla_libero` is a public checkpoint already fine-tuned on LIBERO (2 cameras, 8-D state, 7-D actions), and it's bigger (605M vs 450M).</details>

**Q:** Why did you only evaluate on LIBERO-Spatial?
<details><summary>Answer</summary>Scope and time: it's the suite I set out to reproduce, and each evaluation costs ~40 minutes of GPU time. The model is trained on all four suites, so other suites are a natural extension.</details>

**Q:** What hardware and how long did it take?
<details><summary>Answer</summary>One NVIDIA A40 (46 GB) on a shared college server. Each LoRA run took ~1.5 GPU-hours (6,000 steps); each evaluation at n_action_steps=1 ~35–42 minutes. Two queues ran everything overnight.</details>

**Q:** What did you actually write yourself?
<details><summary>Answer</summary>The experiment design and configs, wrapper scripts that run training/eval with every flag recorded, a queue that runs the whole plan restart-safely, and the analysis scripts that turn logs into tables and plots. The model code is LeRobot's, on purpose.</details>

### Architecture

**Q:** What is SmolVLA, in one sentence?
<details><summary>Answer</summary>A 450M-parameter vision-language-action model: a frozen small VLM (SmolVLM2, first 16 layers) reads camera images, the instruction and the robot state, and a trained ~100M-parameter action expert generates a chunk of 50 future actions with flow matching.</details>

**Q:** Why not just use the VLM to output actions as text tokens, like RT-2 or OpenVLA?
<details><summary>Answer</summary>Action tokens discretise each number into bins and generate them one token at a time: coarse and slow. A continuous action expert outputs precise real-valued actions, a whole chunk at once, which is smoother and faster.</details>

**Q:** Why freeze the VLM?
<details><summary>Answer</summary>It already understands images and language from huge pretraining; robot datasets are small, so training it could damage that knowledge. Freezing is also much cheaper. In SmolVLA's config `train_expert_only=True`.</details>

**Q:** Why only the first 16 VLM layers?
<details><summary>Answer</summary>Speed. The paper found middle-layer features are good enough for control, and skipping the top half roughly halves VLM compute (paper Sec 3.1, Table 8). It's a cost/accuracy trade-off.</details>

**Q:** How does the action expert use the VLM?
<details><summary>Answer</summary>Its layers alternate between cross-attention (action tokens attend to the VLM's keys/values) and self-attention among the action tokens. The VLM runs once per prediction and its keys/values are cached.</details>

**Q:** What is flow matching here?
<details><summary>Answer</summary>Training: mix the true action chunk with noise at a random level and train the expert to predict the direction back to the clean actions (MSE loss). Inference: start from pure noise and take 10 small steps along the predicted direction. It handles multi-modal demonstrations better than plain regression (paper Table 10: 80.25 vs 75.25).</details>

**Q:** What are the input and output shapes?
<details><summary>Answer</summary>Two images 3×256×256, an 8-D state, and the tokenized instruction in; an action chunk (1, 50, 7) out. Internally state/actions are padded to 32 dims so different robots fit one model (from our debug run, `outputs/smoke/2_forward.log`).</details>

### Action chunking

**Q:** What is `n_action_steps`?
<details><summary>Answer</summary>The model predicts 50 actions; `n_action_steps` is how many of them the robot executes before taking a new observation and re-planning. n=1 is fully closed-loop.</details>

**Q:** Why does success drop as n grows?
<details><summary>Answer</summary>The robot acts blind for longer, so it can't correct small errors (like a bowl slipping). Errors compound. Our results: 69 → 56 → 47 → 45% for n = 1, 10, 30, 50.</details>

**Q:** Then why predict 50 actions at all?
<details><summary>Answer</summary>Training on chunks gives smoother, more consistent actions, and on real robots executing several actions per prediction reduces latency and compute. It's a speed/accuracy dial: our n=50 eval took 8.9 min vs 41.9 min at n=1.</details>

**Q:** Is n=1 really better than n=10?
<details><summary>Answer</summary>Not demonstrated with our data: 69% (59.4–77.2) vs 56% (46.2–65.3) overlap. n=1 vs n=30 and vs n=50 are real differences.</details>

### LoRA

**Q:** Explain LoRA.
<details><summary>Answer</summary>Freeze a weight matrix W and learn a low-rank update: W' = W + (α/r)·B·A, where A is r×k and B is d×r with small r. Only A and B train. B starts at zero, so training starts exactly at the base model.</details>

**Q:** What did you apply LoRA to?
<details><summary>Answer</summary>LeRobot's SmolVLA default: q_proj and v_proj in the action expert's attention, plus the 5 small projection layers (state_proj, action_in_proj, action_out_proj, action_time_mlp_in/out). The VLM gets no LoRA. Source: `modeling_smolvla.py:473-482`.</details>

**Q:** What is alpha and what did you use?
<details><summary>Answer</summary>A scaling factor; LeRobot computes scaling = alpha / r. I set alpha = r for every rank, so the scaling stays 1 and only capacity changes.</details>

**Q:** Why a 10× higher learning rate for LoRA?
<details><summary>Answer</summary>The LeRobot PEFT guide recommends it (1e-4 → 1e-3). The update B·A starts from zero with few parameters, so each needs to move further; a full fine-tuning LR would learn too slowly.</details>

**Q:** What's the difference between a LoRA target module and a fully trained module?
<details><summary>Answer</summary>A target module stays frozen and gets a low-rank add-on. A fully trained module (`--peft.full_training_modules`, PEFT's `modules_to_save`) is trained normally and saved with the adapter. Good for small layers that need to change a lot, like the state/action projections.</details>

**Q:** Does LoRA make training faster?
<details><summary>Answer</summary>Not much per step: the forward and backward pass still go through the whole network (~1.2 s/step for us). It saves memory (no optimizer state for frozen weights) and gives tiny checkpoints.</details>

### Evaluation & statistics

**Q:** What is a Wilson interval and why use it?
<details><summary>Answer</summary>A 95% confidence interval for a success proportion that behaves well near 0% and 100%, unlike the simple normal approximation. `lerobot-eval` reports it. E.g. 69/100 → 59.4–77.2%.</details>

**Q:** How did you decide if a difference is real?
<details><summary>Answer</summary>A simple, conservative rule: non-overlapping 95% intervals = real; overlapping = not demonstrated. A two-proportion test would be more sensitive, but I chose a rule that's easy to check and hard to fool myself with.</details>

**Q:** Why 10 episodes per task?
<details><summary>Answer</summary>That's the paper's protocol (Sec 4.1), so numbers are comparable. The cost is wide intervals (~18–20 points for mid-range rates).</details>

**Q:** What are fixed init states and hard resets?
<details><summary>Answer</summary>LIBERO ships fixed starting layouts for each task. Using them, plus a full simulator reset between episodes, means every model is tested on the same 100 situations, which the LeRobot LIBERO docs recommend for reproduction.</details>

### Reproduction

**Q:** Why didn't you match the paper?
<details><summary>Answer</summary>Most likely the public checkpoint isn't the paper's model: it has 605M parameters and keeps all VLM layers (config `num_vlm_layers=0`), while the paper's model is 450M with 16 layers. Its model card reports no LIBERO results or training details. Simulator/software versions and unstated seeds could add a few points, not 21.</details>

**Q:** Could it be your evaluation that's wrong?
<details><summary>Answer</summary>I used LeRobot's official `lerobot-eval` with documented flags and the paper's settings, verified in the log that the right model and n_action_steps=1 were loaded, and pinned all versions. The chunk sweep has the same shape as the paper's Table 13, which suggests the pipeline behaves sensibly.</details>

**Q:** How did you make it reproducible?
<details><summary>Answer</summary>Pinned lerobot 0.7.0 and all package versions (`env/versions.txt`), pinned dataset and checkpoint commits (`env/dataset_revision.txt`), every flag in a config file, fixed seeds, one queue script that runs the whole plan, and one command that rebuilds all tables and plots.</details>

### Results

**Q:** LoRA got 45% vs 69%. Isn't LoRA just worse?
<details><summary>Answer</summary>Under our budget, yes, and that gap is real. But it's not like-for-like: LoRA trained 3% of the parameters for 6,000 steps (~3% of the paper's sample budget), on a smaller model. The fair claim is "two-thirds of the success for ~3% of the trainable parameters and ~1.5 GPU-hours". Longer training is the obvious next test.</details>

**Q:** Why did rank 8 fail?
<details><summary>Answer</summary>It fell to 10%, and its training loss stayed highest (0.488 vs 0.437 for r64), so it underfit. My hypothesis: the input/output projections must change a lot because the base was pretrained on a different robot (SO-100, 6-D actions, vs LIBERO's 7-D end-effector actions), and a rank-8 update is too narrow for that. The placement trend points the same way.</details>

**Q:** Why is rank 32 as good as rank 64?
<details><summary>Answer</summary>Beyond some rank the update has enough capacity for this task and budget, so extra rank adds nothing measurable. 47% vs 45% is well within noise.</details>

**Q:** Which placement is best?
<details><summary>Answer</summary>Fully training the projections scored highest (52%) vs 45% (LoRA on them) and 43% (frozen), but the intervals overlap, so it's not demonstrated with one seed and 100 episodes. I'd need more seeds to claim it.</details>

### Miko JD bridge

**Q:** How would you handle two robots with different action dimensions?
<details><summary>Answer</summary>Pad all actions/states to a maximum size and mask the padding in the loss (SmolVLA already pads to 32), add an embodiment token so the model knows which robot it controls, or give each robot its own output head. With LoRA, one shared base plus a small adapter per robot is cheap.</details>

**Q:** How do world models relate to VLAs?
<details><summary>Answer</summary>A VLA predicts what to do; a world model predicts what will happen if you do it. A world model can be used to plan or check a VLA's actions, to generate synthetic training data, or as an extra training objective that teaches the VLA physics.</details>

**Q:** How would you mix public and internal data?
<details><summary>Answer</summary>Start from a model pretrained on public data (like smolvla_base), fine-tune on internal data with per-dataset sampling weights, standardise camera/state formats (LeRobot's rename_map), and always keep an internal held-out evaluation set.</details>

### "What next?"

**Q:** With two more weeks, what would you do?
<details><summary>Answer</summary>(1) Train LoRA much longer to see how much of the gap to full fine-tuning closes; (2) 3 seeds and more episodes for the placement variants; (3) a properly matched full fine-tuning baseline from smolvla_base with the same budget, so the LoRA comparison is like-for-like.</details>

**Q:** What did you learn?
<details><summary>Answer</summary>Evaluation details matter as much as the model: the execution horizon alone moved success by 24 points, and a public checkpoint can differ from its paper. And with ~100 episodes you need confidence intervals before believing any difference.</details>

---

## 6. Tricky questions

**"Isn't this just running a tutorial?"**
> "The tools are standard, on purpose, so the results are trustworthy and reproducible. The contribution is the measurement:
> I found the public checkpoint scores 69% rather than 90% and traced why, quantified how much re-planning matters,
> and measured where LoRA's limits are, all with confidence intervals and pinned versions. I also found two practical pitfalls:
> LeRobot's default n_action_steps of 50 silently costs about 24 points here, and a repeated `--policy.path` flag is silently ignored."

**"Is your difference significant?"**
> "Some are and some aren't, and I say which. LoRA vs full fine-tuning, rank 8 vs higher ranks, and n=1 vs n≥30 are clear:
> the 95% intervals don't overlap. The placement trend and r32 vs r64 are within noise, so I don't claim them."

**"Why didn't you match the paper?"**
> "The public checkpoint isn't the paper's model: 605M parameters with all VLM layers, vs 450M with 16 in the paper, and its card
> reports no LIBERO numbers. 90% is outside my 59–77% interval, so it isn't noise. Next I'd test a checkpoint trained with the exact paper recipe."

**"Your LoRA is 24 points worse. Why would anyone use it?"**
> "In my setting it trained 33× fewer parameters for ~1.5 GPU-hours. It's a cheap, short run vs a long, expensive one. The question
> worth answering next is how fast that gap closes with more steps; my results are the starting point, not the final word."

**"Why only one seed for ablations?"**
> "GPU time. I prioritised one seed for every ablation plus extra seeds for the main run, so I know the main result is stable
> (45%, 46%). I'm explicit that ablations with overlapping intervals aren't demonstrated."

**"Did you write any model code?"**
> "No, deliberately. I used LeRobot's `lerobot-train`/`lerobot-eval` with documented flags, so anyone can rerun it. My code is the
> experiment plan, configs, and the analysis that turns logs into tables and plots."
