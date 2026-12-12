#!/usr/bin/env python
"""Combine bench_full.py rounds into one table (median over rounds) and write speed.md / speed.csv."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--bench_dir", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--baseline", default="512")
args = ap.parse_args()

runs = defaultdict(list)
for f in sorted(Path(args.bench_dir).expanduser().glob("*_round*.json")):
    d = json.load(open(f))
    runs[d["label"]].append(d)
order = [k for k in ["512", "384", "320", "256", "256_lora", "224", "224_lora"] if k in runs]
order += [k for k in runs if k not in order]


def med(label, fn):
    vals = []
    for d in runs[label]:
        try:
            vals.append(fn(d))
        except (KeyError, TypeError):
            pass
    return (float(np.median(vals)), float(np.min(vals)), float(np.max(vals))) if vals else None


batches = sorted({int(b) for ds in runs.values() for d in ds for b in d["batch"]})
rows, lines = [], []
lines.append(f"# Speed, plain PyTorch ({runs[order[0]][0]['gpu']}, torch {runs[order[0]][0]['torch']})\n")
lines.append(f"Median over {len(runs[order[0]])} rounds; every setup ran once per round, in turn. "
             "Range over rounds in brackets.\n")

for title, key, unit in [("Full model (encoder + decoder + pose head), frames per second", "full_fps", "fps"),
                         ("Encoder alone, frames per second", "encoder_fps", "fps"),
                         ("End to end (CPU crop + full model + copy out), frames per second", "end_to_end_fps", "fps"),
                         ("Peak GPU memory, full model (MB)", "full_peak_mb", "MB")]:
    lines.append(f"\n## {title}\n")
    lines.append("| Setup | " + " | ".join(f"batch {b}" for b in batches) + " |")
    lines.append("|---|" + "---|" * len(batches))
    for label in order:
        cells = []
        for b in batches:
            m = med(label, lambda d: d["batch"][str(b)][key])
            base = med(args.baseline, lambda d: d["batch"][str(b)][key])
            if m is None:
                cells.append("n/a")
                continue
            ratio = f", {m[0] / base[0]:.2f}x" if base and unit == "fps" and label != args.baseline else ""
            cells.append(f"{m[0]:.1f} [{m[1]:.1f}-{m[2]:.1f}]{ratio}" if unit == "fps" else f"{m[0]:.0f}")
            rows.append({"setup": label, "batch": b, "measure": key, "median": m[0], "min": m[1], "max": m[2]})
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

lines.append("\n## Where full-model time goes (ms per batch)\n")
lines.append("| Setup | batch | encoder | decoder layers | pose head (4 calls) | rest | total |")
lines.append("|---|---|---|---|---|---|---|")
for label in order:
    for b in batches:
        parts = {}
        for name in ["encoder", "decoder_layers", "pose_head_4_calls", "rest", "total"]:
            m = med(label, lambda d: d["batch"][str(b)]["parts_ms_per_batch"][name])
            if m:
                parts[name] = m[0]
                rows.append({"setup": label, "batch": b, "measure": f"part_{name}_ms", "median": m[0],
                             "min": m[1], "max": m[2]})
        if parts:
            lines.append(f"| {label} | {b} | " + " | ".join(f"{parts[n]:.1f}" for n in
                         ["encoder", "decoder_layers", "pose_head_4_calls", "rest", "total"]) + " |")

lines.append("\n## One image per call (the repo's normal call)\n")
lines.append("| Setup | pipeline ms per frame | CPU crop ms per image | batched vs one-at-a-time, max mm |")
lines.append("|---|---|---|---|")
for label in order:
    p = med(label, lambda d: d["pipeline_ms_median"])
    c = med(label, lambda d: d["crop_cpu_ms_per_image"])
    v = med(label, lambda d: d["batched_vs_single_max_mm"])
    lines.append(f"| {label} | {p[0]:.1f} [{p[1]:.1f}-{p[2]:.1f}] | {c[0]:.1f} | {v[2]:.3f} |")
    rows.append({"setup": label, "batch": 1, "measure": "pipeline_ms", "median": p[0], "min": p[1], "max": p[2]})

out = Path(args.out_dir).expanduser()
out.mkdir(parents=True, exist_ok=True)
(out / "speed.md").write_text("\n".join(lines) + "\n")
with open(out / "speed.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["setup", "batch", "measure", "median", "min", "max"])
    w.writeheader()
    w.writerows(rows)
print("\n".join(lines))
