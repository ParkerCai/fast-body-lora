#!/usr/bin/env python
"""
Image-encoder throughput (frames per second) by input size and batch size.

At batch size 1 on a fast GPU, most of the time is fixed per-layer overhead, so a smaller
image barely helps. Processing many frames at once is the realistic setting for large
video collections, and there the encoder's cost should follow the number of image tokens.

  python bench_throughput.py --out ~/projects/cs5100-out/bench/throughput.json
"""

import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--sizes", default="512,384,320,256,224")
ap.add_argument("--batches", default="1,8,32")
ap.add_argument("--repo", default=os.path.expanduser("~/projects/fast-sam-3d-body"))
args = ap.parse_args()

os.environ.update({
    "USE_COMPILE": "0", "USE_COMPILE_BACKBONE": "0", "USE_TRT_BACKBONE": "0",
    "MHR_USE_CUDA_GRAPH": "0", "LAYER_DTYPE": "fp32", "DEBUG_NAN": "0",
})
sys.path.insert(0, args.repo)
os.chdir(args.repo)

import contextlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from sam_3d_body import load_sam_3d_body_hf


def main():
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        model, _ = load_sam_3d_body_hf("facebook/sam-3d-body-dinov3")
    enc = model.backbone.float().eval()
    n_enc = sum(p.numel() for p in enc.parameters())
    print(f"encoder parameters: {n_enc:,}")

    rows = []
    for precision in ("fp32", "fp16"):
        for size in [int(s) for s in args.sizes.split(",")]:
            for batch in [int(b) for b in args.batches.split(",")]:
                x = torch.randn(batch, 3, size, size, device="cuda")
                reps = max(5, 96 // batch)

                def step():
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=precision == "fp16"):
                        out = enc(x, extra_embed=None)
                    return out[-1] if isinstance(out, tuple) else out

                for _ in range(3):
                    feats = step()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                times = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    step()
                    torch.cuda.synchronize()
                    times.append(time.perf_counter() - t0)
                ms = float(np.median(times) * 1000)
                row = {
                    "precision": precision, "size": size, "batch": batch,
                    "tokens": int(feats.shape[-1] * feats.shape[-2]),
                    "ms_per_batch": ms, "ms_per_frame": ms / batch, "frames_per_second": 1000 * batch / ms,
                    "peak_memory_mb": torch.cuda.max_memory_allocated() / 2**20,
                }
                rows.append(row)
                print(f"{precision} size {size} batch {batch:2d}: {row['ms_per_frame']:6.2f} ms/frame, "
                      f"{row['frames_per_second']:7.1f} frames/s, peak {row['peak_memory_mb']:.0f} MB")

    out = Path(os.path.expanduser(args.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                   "encoder_parameters": n_enc, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
