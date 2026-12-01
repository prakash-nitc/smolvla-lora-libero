"""Smoke test (2): load SmolVLA, push one real LIBERO sample through it, print shapes and parameter counts.

Writes:
  env/dataset_revision.txt          exact commit SHAs of the dataset and both checkpoints (for reproducibility)
  results/model_summary.json        parameter counts and the module names LoRA can target
Run: python analysis/smoke_forward.py
"""
import json
import re
from pathlib import Path

import torch
from huggingface_hub import HfApi

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

DATASET = "lerobot/libero"
BASE = "lerobot/smolvla_base"
PUBLIC = "HuggingFaceVLA/smolvla_libero"

# --- 1. pin exact revisions ---------------------------------------------------------------
api = HfApi()
revs = {
    DATASET: api.dataset_info(DATASET).sha,
    BASE: api.model_info(BASE).sha,
    PUBLIC: api.model_info(PUBLIC).sha,
}
Path("env/dataset_revision.txt").write_text("".join(f"{k} {v}\n" for k, v in revs.items()))
print("revisions:", revs)


def shapes(d):
    return {k: (tuple(v.shape), str(v.dtype)) if torch.is_tensor(v) else type(v).__name__ for k, v in d.items()}


# --- 2. one real dataset sample -------------------------------------------------------------
ds = LeRobotDataset(DATASET, revision=revs[DATASET], episodes=[0])
sample = ds[0]
print("dataset fps:", ds.fps, "| total episodes in repo:", ds.meta.total_episodes)
print("one dataset sample:", json.dumps(shapes(sample), indent=1))
print("task string:", sample.get("task"))

summary = {"revisions": revs}
for name in (BASE, PUBLIC):
    policy = SmolVLAPolicy.from_pretrained(name).to("cuda").eval()
    cfg = policy.config
    total = sum(p.numel() for p in policy.parameters())
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    # parameter count per top-level block of the model
    groups = {}
    for n, p in policy.named_parameters():
        key = ".".join(n.split(".")[:3])
        groups[key] = groups.get(key, 0) + p.numel()
    lora_candidates = sorted({re.sub(r"\.\d+\.", ".N.", n) for n, _ in policy.named_modules()
                              if re.search(r"(q_proj|v_proj|k_proj|o_proj|state_proj|action_in_proj|action_out_proj|action_time_mlp_in|action_time_mlp_out)$", n)})
    info = {
        "total_params": total,
        "trainable_params_as_loaded": trainable,
        "params_by_block": groups,
        "chunk_size": cfg.chunk_size,
        "n_action_steps": cfg.n_action_steps,
        "num_steps_flow_matching": getattr(cfg, "num_steps", None),
        "num_vlm_layers": getattr(cfg, "num_vlm_layers", None),
        "resize_imgs_with_padding": getattr(cfg, "resize_imgs_with_padding", None),
        "freeze_vision_encoder": getattr(cfg, "freeze_vision_encoder", None),
        "train_expert_only": getattr(cfg, "train_expert_only", None),
        "input_features": {k: list(v.shape) for k, v in cfg.input_features.items()},
        "output_features": {k: list(v.shape) for k, v in cfg.output_features.items()},
        "lora_candidate_modules": lora_candidates,
    }
    summary[name] = info
    print(f"\n===== {name} =====")
    print(json.dumps({k: v for k, v in info.items() if k != "params_by_block"}, indent=1))

    # forward pass: only the LIBERO-trained checkpoint has LIBERO's camera/state features and stats
    if name == PUBLIC:
        pre, post = make_pre_post_processors(cfg, pretrained_path=name)
        batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in sample.items()}
        batch = pre(batch)
        print("after preprocessor:", json.dumps(shapes(batch), indent=1))
        with torch.no_grad():
            chunk = policy.predict_action_chunk(batch)
        print("predicted action chunk shape:", tuple(chunk.shape), "(batch, chunk_size, action_dim)")
        info["forward_input_shapes"] = {k: str(v) for k, v in shapes(batch).items()}
        info["predicted_chunk_shape"] = list(chunk.shape)
        # (the training-style loss forward needs a 50-step action chunk from the dataloader;
        #  it is exercised by smoke test (3), the 20-step training run)
    del policy
    torch.cuda.empty_cache()

Path("results").mkdir(exist_ok=True)
Path("results/model_summary.json").write_text(json.dumps(summary, indent=1))
print("\nwrote env/dataset_revision.txt and results/model_summary.json")
