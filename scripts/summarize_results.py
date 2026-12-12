#!/usr/bin/env python
"""
Collect every scored run into the project's results folder:
  results/runs/<name>.json      a copy of each run's results file (successful or not)
  results/train_logs/<run>.json a copy of each training log
  results/all_results.csv       one row per scored run
  results/summary.md            test results by size and method, mean and spread over seeds
  results/gpu_time.csv          measured wall-clock time of each GPU job

  python summarize_results.py --out_root ~/projects/cs5100-out --results "<project>/results"
"""

import argparse
import csv
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out_root", default="~/projects/cs5100-out")
ap.add_argument("--results", required=True)
args = ap.parse_args()
root = Path(args.out_root).expanduser()
res_dir = Path(args.results).expanduser()
(res_dir / "runs").mkdir(parents=True, exist_ok=True)
(res_dir / "train_logs").mkdir(parents=True, exist_ok=True)


def copy_public(src, dst):
    """Copy a text file, writing the home folder as ~ so the copy is safe to publish."""
    text = Path(src).read_text(encoding="utf-8").replace(str(Path.home()), "~")
    Path(dst).write_text(text, encoding="utf-8")

METHOD_NAMES = {
    "head_only": "Head only, gradient training (proposal method)",
    "ridge": "Head only, closed-form edit",
    "linear_edit": "Feature edit after encoder, linear (extra layer)",
    "conv_edit": "Feature edit after encoder, small network (extra layers)",
    "lora_r16": "Encoder LoRA r16, feature distillation",
    "lora_r64e20": "Encoder LoRA r64, feature distillation",
    "lora_pose": "Encoder LoRA r16, pose-output distillation (final method)",
    "lora_feat": "Encoder LoRA r16, feature distillation (step 3 control)",
    "lora_featpose": "Encoder LoRA r16, feature + pose-output distillation",
    "lora_featpa": "Encoder LoRA r16, feature + aligned-pose distillation",
    "lora_posetok": "Encoder LoRA r16, pose-output + pose-token distillation",
    "lora_pose12k": "Encoder LoRA r16, pose-output distillation, 12,000 frames",
}


def parse(name):
    """Returns (method, seed) from an eval folder name."""
    m = re.match(r"eval_(?:val|test)_lora_\d+_(.+?)(?:_seed(\d+))?(?:_merged)?$", name)
    if m:
        return f"lora_{m.group(1)}", int(m.group(2) or 0)
    m = re.match(r"eval_\d+_seed(\d+)$", name) or re.match(r"eval_seed(\d+)$", name)
    if m:
        return "head_only", int(m.group(1))
    for key in ["ridge", "linear_edit", "conv_edit"]:
        if name.endswith(key):
            return key, 0
    return name.replace("eval_", ""), 0


# One entry per real folder; a seed-named link wins over the older name of the same folder.
by_real = {}
for d in sorted(root.glob("eval_*")):
    f = d / "results.json"
    if not f.exists():
        continue
    real = d.resolve()
    if real not in by_real or "_seed" in d.name:
        by_real[real] = d

rows = []
for d in sorted(by_real.values(), key=lambda p: p.name):
    data = json.load(open(d / "results.json"))
    copy_public(d / "results.json", res_dir / "runs" / f"{d.name}.json")
    rec = data.get("recovery")
    if not rec:
        for run, r in data["runs"].items():
            rows.append({"name": d.name, "method": "baseline_only", "run": run, "n_frames": r["n_frames"],
                         "split": "validation" if r["n_frames"] == 1000 else "test",
                         "C_pa_mpjpe": r["pa_mpjpe"], "C_mpjpe": r["mpjpe"]})
        continue
    a, b, c = (data["runs"][rec[k]] for k in ["standard", "reduced", "adapted"])
    method, seed = parse(d.name)
    rows.append({
        "name": d.name, "method": method, "seed": seed, "run": rec["adapted"],
        # the first runs (at 384) were named without the size
        "size": int((re.findall(r"(?<!\d)\d{3}(?!\d)", rec["reduced"] + " " + d.name) or ["384"])[0]),
        "n_frames": c["n_frames"],
        "split": "validation" if c["n_frames"] == 1000 else "test",
        "A_pa_mpjpe": a["pa_mpjpe"], "A_mpjpe": a["mpjpe"], "B_pa_mpjpe": b["pa_mpjpe"], "B_mpjpe": b["mpjpe"],
        "C_pa_mpjpe": c["pa_mpjpe"], "C_mpjpe": c["mpjpe"],
        "pa_recovered_pct": rec["pa_mpjpe"]["recovered_percent"],
        "pa_removed_mm": rec["pa_mpjpe"]["error_removed_by_training_mm"],
        "pa_ci_lo": rec["pa_mpjpe"]["error_removed_ci95_mm"][0], "pa_ci_hi": rec["pa_mpjpe"]["error_removed_ci95_mm"][1],
        "mpjpe_recovered_pct": rec["mpjpe"]["recovered_percent"],
        "mpjpe_removed_mm": rec["mpjpe"]["error_removed_by_training_mm"],
        "mpjpe_ci_lo": rec["mpjpe"]["error_removed_ci95_mm"][0],
        "mpjpe_ci_hi": rec["mpjpe"]["error_removed_ci95_mm"][1],
    })

fields = ["name", "split", "size", "method", "seed", "run", "n_frames", "A_pa_mpjpe", "A_mpjpe", "B_pa_mpjpe",
          "B_mpjpe", "C_pa_mpjpe", "C_mpjpe", "pa_recovered_pct", "pa_removed_mm", "pa_ci_lo", "pa_ci_hi",
          "mpjpe_recovered_pct", "mpjpe_removed_mm", "mpjpe_ci_lo", "mpjpe_ci_hi"]
with open(res_dir / "all_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

for log in root.glob("*/train_log.json"):
    if not log.parent.is_symlink():
        copy_public(log, res_dir / "train_logs" / f"{log.parent.name}.json")
for log in root.glob("*/fit_log.json"):
    copy_public(log, res_dir / "train_logs" / f"{log.parent.name}_fit.json")
if (root / "gpu_time.csv").exists():
    shutil.copy(root / "gpu_time.csv", res_dir / "gpu_time.csv")


def ms(vals):
    vals = np.array(vals, dtype=float)
    return f"{vals.mean():.1f}" + (f" ± {vals.std(ddof=1):.1f}" if len(vals) > 1 else "")


lines = ["# Results by size and method\n",
         "A = standard size (512), B = reduced size unchanged, C = reduced size after the method.",
         "Errors in mm on 12 limb joints. Recovery = share of the error added by reducing that the method removes.",
         "With more than one seed: mean ± standard deviation over seeds.\n"]
for split, title in [("test", "Test frames (2,000)"), ("validation", "Validation frames (1,000)")]:
    groups = defaultdict(list)
    for r in rows:
        # runs that compare several sizes or several settings are in all_results.csv only
        known = r["method"] in METHOD_NAMES or r["method"].startswith("lora_")
        if r["split"] == split and "size" in r and known:
            groups[(r["size"], r["method"])].append(r)
    if not groups:
        continue
    lines += [f"\n## {title}\n",
              "| Size | Method | Seeds | A PA | B PA | C PA | PA recovered | A MPJPE | B MPJPE | C MPJPE | MPJPE recovered |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (size, method), g in sorted(groups.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
        # keep one row per seed (a merged and an unmerged run of the same seed count once)
        seen = {}
        for r in g:
            seen[r["seed"]] = r
        g = list(seen.values())
        col = lambda k: [r[k] for r in g]
        lines.append(
            f"| {size} | {METHOD_NAMES.get(method, method)} | {len(g)} | {g[0]['A_pa_mpjpe']:.1f} | "
            f"{g[0]['B_pa_mpjpe']:.1f} | {ms(col('C_pa_mpjpe'))} | {ms(col('pa_recovered_pct'))}% | "
            f"{g[0]['A_mpjpe']:.1f} | {g[0]['B_mpjpe']:.1f} | {ms(col('C_mpjpe'))} | "
            f"{ms(col('mpjpe_recovered_pct'))}% |")
(res_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print(f"\n{len(rows)} rows written to {res_dir / 'all_results.csv'}")
