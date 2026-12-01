# 00 · Start here

Status: **PARTIAL**. The story and reading map are DONE; the final numbers arrive as the experiments finish (see `RESULTS.md`).

---

## The project in one breath (30 seconds)

> "I took SmolVLA, a small open-source vision-language-action model for robot arms, and tested it on the
> LIBERO-Spatial simulation benchmark with the paper's evaluation protocol. The public checkpoint scored 69%,
> not the 90% in the paper, and I traced the likely reason. Then I fine-tuned the base model with LoRA, training
> about 3 million parameters instead of the roughly 100 million a full fine-tune trains, compared it against the fully fine-tuned
> checkpoint, and ran small ablations on LoRA rank and on where the adapters go, all with confidence intervals."

## The story, step by step (2 minutes)

**1. What is the model?**
SmolVLA is a robot "brain" with two parts:
- a **vision-language model** (VLM) that looks at 2 camera images and reads the instruction ("pick up the black bowl … and place it on the plate"). This part is **frozen** (never trained by us).
- an **action expert**, a smaller network that turns what the VLM understood into the **next 50 arm movements** (an "action chunk"). Each movement is 7 numbers: how to move/rotate the hand (6) + open/close the gripper (1).

**2. How do we test it?**
LIBERO-Spatial: a simulated robot arm, 10 tasks, all "pick up the black bowl [somewhere] and place it on the plate",
where the bowl's *position* changes. We run each task **10 times** (100 tries total) and count successes.
Because 100 tries is a small sample, every success rate gets a **95% confidence interval** (Wilson interval).

**3. Deliverable 1: Reproduction.**
The paper reports **90%** on LIBERO-Spatial. We downloaded the public fully fine-tuned checkpoint and tested it
exactly as the paper describes (10 tries per task, re-plan after every movement).
Result: **69%** (95% interval 59–77%), source `results/eval/public_nas1.json`. The paper's 90% is outside our interval,
so the gap is real. Most likely reason: the public checkpoint is **not the paper's exact model** (it is bigger: 605M parameters, keeps
all VLM layers, and has no published training details).

Also part of deliverable 1: the **chunk-length sweep**. The model predicts 50 movements at a time. How many should
the robot actually perform before looking again? We test 1, 10, 30 and 50. *(Result: PENDING; see `RESULTS.md`.)*

**4. Deliverable 2: LoRA vs full fine-tuning.**
Normal fine-tuning of SmolVLA trains the whole action expert (~100M parameters). **LoRA** freezes those weights
and adds small trainable "correction" matrices to a few layers: about **3M parameters, ~33× fewer**.
We LoRA-fine-tune the *base* model on LIBERO demonstrations and test it with the identical protocol.
*(Result: PENDING.)* Honest caveat: our LoRA run is short (6,000 steps) because of limited GPU time, while the public
model was trained much longer, so this is "cheap and short vs expensive and long".

**5. Deliverable 3: Ablations.**
We retrain LoRA changing **one thing at a time**:
- **Rank** (8 / 32 / 64): how big the correction matrices are.
- **Placement**: LoRA only on attention layers, vs attention + fully training the small input/output layers.
*(Results: PENDING.)* For each comparison we say whether the difference is real (confidence intervals don't overlap) or noise.

**6. The honesty rule.** Every number in the docs points to a results or log file. Where we don't match the paper, we say so.

---

## Reading order

| # | File | Time | What you get |
|---|---|---|---|
| 1 | this file | 15 min | the story |
| 2 | `01_CONCEPTS.md` | 1 h | every idea, analogy first (LIBERO, VLA, flow matching, action chunks, LoRA, confidence intervals) |
| 3 | `02_ARCHITECTURE.md` | 20 min | the model diagram with real tensor shapes |
| 4 | `RESULTS.md` | 20 min | all numbers and what they mean |
| 5 | `INTERVIEW_PREP.md` | 1 h | pitch, resume-bullet defense, ~30 Q&As, tricky questions *(written once results are in)* |
| 6 | `DECISIONS.md` | skim | why each choice was made; each has a one-sentence interview answer |
| – | `TROUBLESHOOTING.md` | only if asked | server setup problems (you need one sentence: "the server's GPU driver needed matching PyTorch builds") |

## Tiny glossary

- **VLA**: vision-language-action model: images + text in, robot actions out.
- **Action chunk**: the 50 future movements predicted at once.
- **`n_action_steps`**: how many of those 50 the robot performs before looking again (1 = look every step).
- **Flow matching**: how the action expert generates actions: start from random noise, refine it in 10 steps into the right movements.
- **LoRA**: freeze a big weight matrix, learn a small low-rank add-on `(α/r)·B·A` instead.
- **Rank (r)**: size of that add-on; bigger = more trainable parameters.
- **Wilson 95% CI**: the plausible range for the true success rate given 100 tries.
- **Checkpoint**: a saved copy of a model's weights.
- **Behavior cloning**: training by copying human demonstrations.
