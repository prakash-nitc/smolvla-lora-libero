# 02 · Architecture: SmolVLA and our pipeline

Status: **DONE** (model section, checked against the installed code) · pipeline results **PENDING**

All code references are to the installed package `lerobot 0.7.0`
(`~/venvs/smolvla/lib/python3.12/site-packages/lerobot/policies/smolvla/`).
All shapes come from a real debug run: `outputs/smoke/2_forward.log` and `results/model_summary.json`.

---

## 1. The picture

**Analogy first.** SmolVLA is like a driver with two brains:
- a **"seeing and reading" brain** (the VLM) that looks at the scene and reads the instruction, and
- a smaller **"hands" brain** (the action expert) that turns that understanding into the next 50 small arm movements.

The hands brain keeps *asking* the seeing brain what it noticed (attention), but only the hands brain is trained when we fine-tune.

```
 INPUTS (one time step)                                   SmolVLA (lerobot/smolvla_base, 450M params)
 ─────────────────────                                    ─────────────────────────────────────────────
 camera 1 "image"  (agent view)  3×256×256 ─┐
 camera 2 "image2" (wrist view)  3×256×256 ─┼─► SigLIP vision encoder ─► 64 visual tokens / image ─┐
                                            │   (images padded/resized to 512×512)                  │
 instruction "put the white mug on the…"  ──┼─► tokenizer ─► 22 language tokens (this example)    ├─► VLM: SmolVLM2,
                                            │                                                       │   first 16 layers only
 robot state  8 numbers  ──► pad to 32 ─► state_proj (Linear) ─► 1 state token ────────────────────┘   (FROZEN)
                                                                                                         │  keys/values
                                                                                                         ▼
 noisy action chunk 50×32 ─► action_in_proj + time MLP ─► 50 action tokens ─► ACTION EXPERT (trained) ◄──┘
                                                                              16 layers, 0.75× VLM width,
                                                                              cross-attn + self-attn interleaved
                                                                                     │
                                                                                     ▼
                                                             action_out_proj ─► "velocity" 50×32
                                                                                     │  repeat 10 times
                                                                                     ▼  (flow matching)
                                                         OUTPUT: action chunk  (1, 50, 7)  = 50 future actions,
                                                                 each 7 numbers: 6-D end-effector change + gripper
```

```mermaid
flowchart LR
  A[2 camera images<br/>3×256×256 each] --> V[VLM: SmolVLM2<br/>first 16 layers, frozen]
  L[instruction text] --> V
  S[robot state 8-D] --> SP[state_proj] --> V
  N[noise 50×32] --> E[Action expert<br/>trained]
  V -- keys/values --> E
  E -->|10 denoising steps| O[action chunk 50×7]
```

## 2. Shapes from our real debug run

From `outputs/smoke/2_forward.log` (one LIBERO frame pushed through `HuggingFaceVLA/smolvla_libero`):

| Tensor | Shape | Meaning |
|---|---|---|
| `observation.images.image` | (1, 3, 256, 256) | agent-view camera |
| `observation.images.image2` | (1, 3, 256, 256) | wrist camera |
| `observation.state` | (1, 8) | robot state (end-effector position/orientation + gripper) |
| `observation.language.tokens` | (1, 22) | the instruction, tokenized (length varies by instruction) |
| `action` (one dataset step) | (1, 7) | 6-D end-effector change + 1 gripper |
| **predicted action chunk** | **(1, 50, 7)** | (batch, chunk_size, action_dim) |

State and actions are zero-padded to 32 numbers inside the model (`max_state_dim = max_action_dim = 32`,
`configuration_smolvla.py:41-42`), so one model can handle robots with different numbers of joints.

## 3. Where each piece lives in the code

| Piece | Code | What it does |
|---|---|---|
| VLM backbone name | `configuration_smolvla.py:85` | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` |
| Keep only first N VLM layers | `smolvlm_with_expert.py:102-105` | cuts the language model to `num_vlm_layers` (16 for `smolvla_base`) |
| Expert width | `smolvlm_with_expert.py:110`, `configuration_smolvla.py:99` | expert hidden size = 0.75 × VLM hidden size |
| Cross/self attention interleave | `configuration_smolvla.py:90,98` | `attention_mode="cross_attn"`, a self-attention layer every 2 layers |
| State → 1 token | `modeling_smolvla.py:561`, used at `:671` | `state_proj` linear layer |
| Actions in/out | `modeling_smolvla.py:564-565` | `action_in_proj`, `action_out_proj` |
| Timestep embedding | `modeling_smolvla.py:567-570`, `:722-724` | `action_time_mlp_in/out` |
| Training loss (flow matching) | `modeling_smolvla.py:741-773` | noisy actions in, predict velocity, MSE loss |
| Noise level sampling | `modeling_smolvla.py:601-602` | flow time sampled from a Beta(1.5, 1.0) distribution |
| Inference: 10 Euler steps | `modeling_smolvla.py:800-826` | VLM run once (cached), expert run 10× from noise to actions |
| Action queue (`n_action_steps`) | `modeling_smolvla.py:174-175`, `:270-285` | keep the first `n_action_steps` actions of the chunk, pop one per env step, re-plan when empty |
| Default LoRA targets | `modeling_smolvla.py:473-482` | expert `q_proj`/`v_proj` + the 5 projection layers above |

## 4. Parameter counts (from `results/model_summary.json`)

| Model | Total params | Trained in normal fine-tuning | VLM layers |
|---|---|---|---|
| `lerobot/smolvla_base` (we start from this) | 450,046,176 | 99,880,992 (action expert + projections; VLM frozen) | 16 |
| `HuggingFaceVLA/smolvla_libero` (public, fully fine-tuned) | 604,934,176 | 97,451,872 | all (config `num_vlm_layers=0` = "don't cut", see `smolvlm_with_expert.py:102`) |
| Our LoRA, rank 64, default targets | 453,016,800 | **2,970,624** (`outputs/smoke/3_train.log`) | 16 |

**Plain-English takeaways:**
- Even "full" fine-tuning of SmolVLA only trains the ~100M-parameter action expert; the VLM is frozen
  (`freeze_vision_encoder=True`, `train_expert_only=True` in both configs).
- LoRA rank 64 trains about **2.97M** parameters, roughly 33× fewer than that.
- The public LIBERO checkpoint is **larger** than the paper's 450M model, because it keeps all VLM layers.
  This matters when we compare against it (see `RESULTS.md`).

## 5. Our pipeline

```
 lerobot/libero dataset (pinned commit a1aaacb…)
        │
        ▼
 lerobot-train  --policy.path=lerobot/smolvla_base  --peft.method_type=LORA …   (scripts/train.sh + configs/train_*.args)
        │   6,000 steps × batch 32 (decision D9); checkpoint every 2,000 steps
        ▼
 adapter checkpoint (adapter_model.safetensors, ~LoRA weights only)
        │
        ▼
 lerobot-eval  LIBERO-Spatial, 10 tasks × 10 episodes, hard resets, fixed init states, seed 1000,
               n_action_steps = 1  (scripts/eval.sh + configs/eval_protocol_nas1.args)
        │
        ▼
 outputs/eval/<run>/eval_info.json  ──►  analysis/collect_results.py ──► results/all_runs.csv ──► plots
```

The **public checkpoint** goes through the exact same `lerobot-eval` step, with the same protocol config.
