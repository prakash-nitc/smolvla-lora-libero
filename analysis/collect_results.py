"""Collect every evaluation and training run into one table: results/all_runs.csv

Reads (on the server, where outputs/ lives):
  outputs/eval/<run>/eval_info.json   success rate, Wilson CI, episodes      (written by lerobot-eval)
  outputs/eval/<run>/command.txt      eval wall time                          (written by scripts/eval.sh)
  outputs/logs/train_<run>_*.log      trainable/total params, wall time, final loss (written by scripts/train.sh)
  results/model_summary.json          parameter counts of the public checkpoint  (analysis/smoke_forward.py)
Writes:
  results/all_runs.csv, and a copy of each eval_info.json in results/eval/<run>.json (small, committed)
Run: python analysis/collect_results.py
"""
import csv
import glob
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = ROOT / "results" / "all_runs.csv"
(ROOT / "results" / "eval").mkdir(parents=True, exist_ok=True)

summary = json.loads((ROOT / "results" / "model_summary.json").read_text())
PUBLIC = summary["HuggingFaceVLA/smolvla_libero"]


def train_log_info(train_name):
    """Parse the newest complete training log of a run (e.g. 'train_lora_r64_s1000')."""
    logs = sorted(glob.glob(str(ROOT / f"outputs/logs/train_{train_name}_*.log")))
    for log in reversed(logs):
        text = Path(log).read_text(errors="ignore").replace("\r", "\n")
        wall = re.search(r"wall_seconds=(\d+) exit=0", text)
        if not wall:
            continue  # incomplete/failed attempt
        steps = re.findall(r"step:(\d+K?) ", text)
        losses = re.findall(r"step:\S+ .*?loss:([0-9.]+)", text)
        return {
            "trainable_params": int(re.search(r"num_learnable_params=(\d+)", text).group(1)),
            "total_params": int(re.search(r"num_total_params=(\d+)", text).group(1)),
            "train_steps": int(re.search(r"cfg\.steps=(\d+)", text).group(1)),
            "batch_size": int(re.search(r"effective batch size: (\d+)", text).group(1)),
            "train_wall_hours": round(int(wall.group(1)) / 3600, 2),
            "final_train_loss": float(losses[-1]) if losses else None,
            "train_log": str(Path(log).relative_to(ROOT)),
        }
    return None


rows = []
for info_path in sorted(glob.glob(str(ROOT / "outputs/eval/*/eval_info.json"))):
    run = Path(info_path).parent.name
    if run.startswith("smoke"):
        continue
    overall = json.loads(Path(info_path).read_text())["overall"]
    cmd = (Path(info_path).parent / "command.txt").read_text()
    nas = int(re.search(r"--policy\.n_action_steps=(\d+)", cmd).group(1))
    eval_wall = re.search(r"wall_seconds=(\d+)", cmd)
    row = {
        "run": run,
        "success_pct": round(overall["pc_success"], 1),
        "ci95_low": round(overall["pc_success_ci95"][0], 1),
        "ci95_high": round(overall["pc_success_ci95"][1], 1),
        "n_success": overall["n_success"],
        "n_episodes": overall["n_episodes"],
        "n_action_steps": nas,
        "eval_wall_minutes": round(int(eval_wall.group(1)) / 60, 1) if eval_wall else None,
        "result_file": f"results/eval/{run}.json",
    }
    if run.startswith("public_"):
        row.update(model="public full fine-tune (HuggingFaceVLA/smolvla_libero)", group="public",
                   rank=None, placement="full fine-tune (action expert)", seed=None,
                   trainable_params=PUBLIC["trainable_params_as_loaded"], total_params=PUBLIC["total_params"])
    else:
        m = re.match(r"lora_(r(\d+)|attn_only|attn_fullproj)_s(\d+)_nas\d+", run)
        variant, rank, seed = m.group(1), m.group(2), int(m.group(3))
        placement = {"attn_only": "LoRA q/v only",
                     "attn_fullproj": "LoRA q/v + fully trained projections"}.get(variant, "LoRA q/v + LoRA projections (default)")
        row.update(model=f"LoRA {variant}", group="rank" if rank else "placement",
                   rank=int(rank) if rank else 64, placement=placement, seed=seed)
        tinfo = train_log_info(f"train_lora_{variant}_s{seed}")
        if tinfo:
            row.update(tinfo)
    row["pct_of_public_trainable"] = round(100 * row["trainable_params"] / PUBLIC["trainable_params_as_loaded"], 2) \
        if row.get("trainable_params") else None
    rows.append(row)
    shutil.copy(info_path, ROOT / row["result_file"])

cols = ["run", "model", "group", "rank", "placement", "seed", "n_action_steps", "success_pct", "ci95_low",
        "ci95_high", "n_success", "n_episodes", "trainable_params", "total_params", "pct_of_public_trainable",
        "train_steps", "batch_size", "train_wall_hours", "final_train_loss", "eval_wall_minutes",
        "result_file", "train_log"]
with open(OUT_CSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c) for c in cols})
print(f"wrote {OUT_CSV.relative_to(ROOT)} ({len(rows)} runs)")
for r in rows:
    print(f"  {r['run']:<32} {r['success_pct']:>5}%  [{r['ci95_low']}, {r['ci95_high']}]  trainable={r.get('trainable_params')}")
