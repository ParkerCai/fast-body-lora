# Results index

Teacher: Fast SAM 3D Body at 512. Student: same model at 256 (primary) and 224 (secondary).
Data: 3DPW. Errors in mm on 12 limb joints. Ground-truth boxes and camera, body-only inference, plain PyTorch, RTX 5090.

- A = 512 unchanged
- B = reduced size unchanged
- C = reduced size after the method
- Recovery = (B − C) / (B − A)

## Final method

Rank-16 LoRA on the encoder (0.56% of the weights), trained so the reduced-size model's 3D keypoints match
the 512 model's keypoints on 3,000 3DPW training frames. No 3DPW labels are used for training.
Decoder and pose head stay frozen. The LoRA weights are merged into the encoder afterwards,
so the model at inference has the same layers and the same speed as before.

Chosen on validation only. Each seed was scored on the test set once.

### Test set (2,000 frames), mean ± std over 3 seeds

| Size | A PA | B PA | C PA | PA recovered | A MPJPE | B MPJPE | C MPJPE | MPJPE recovered |
|---|---|---|---|---|---|---|---|---|
| 256 | 41.9 | 45.6 | 44.5 ± 0.1 | 30.3 ± 1.9% | 61.2 | 68.2 | 63.8 ± 0.1 | 62.3 ± 0.8% |
| 224 | 41.9 | 48.7 | 45.8 ± 0.0 | 43.1 ± 0.5% | 61.2 | 72.7 | 65.0 ± 0.2 | 66.9 ± 2.0% |

95% intervals for the error removed (bootstrap over the 24 test sequences), worst seed:
256: PA 0.4 to 1.6 mm, MPJPE 2.8 to 5.9 mm. 224: PA 2.2 to 3.6 mm, MPJPE 5.7 to 9.3 mm. None include zero.

Stretch goals: ≥ 50% MPJPE recovery (met at both sizes), ≥ 25% PA-MPJPE recovery (met at both sizes).

### Speed (full model, frames per second, median of 3 rounds)

| Size | Batch 1 | Batch 8 | Batch 16 | Batch 32 | Batch 32 vs 512 |
|---|---|---|---|---|---|
| 512 | 16.2 | 47.9 | 54.8 | 59.4 | 1.00× |
| 256 | 17.2 | 113.7 | 164.4 | 194.0 | 3.27× |
| 224 | 17.0 | 117.4 | 176.6 | 233.9 | 3.94× |

- No speed gain at batch 1: the fixed cost per call (about 22 ms encoder, 37 ms decoder + pose head + rest) does not shrink with the input.
- The gain appears with batching. Merged LoRA costs nothing.
- Batch-32 accuracy equals one-at-a-time accuracy (see `speed/batched_accuracy_check*.json`).
- Not measured: the repo's compiled mode.

## Methods that did not work (kept on purpose)

| Size | Method | Test PA recovered | Test MPJPE recovered |
|---|---|---|---|
| 384, 320 | Head-only training (proposal method) | negative | negative |
| 256 | Head-only training, 3 seeds | −28% | 17% |
| 256 | Head-only closed-form edit | −31% | 0% |
| 256 | Linear / small-network feature edit | −39% / −32% | 18% / 14% |
| 256 | LoRA with feature distillation, 3 seeds | 17% | 49% |
| 224 | LoRA with feature distillation | −22% | 31% |
| 224 | Head-only training, 3 seeds | 2% | 34% |

Validation-only variants at 256 (no gain over the final method): feature + pose, feature + aligned pose,
pose + pose token, 12,000 training frames, rank 64.

## Files

| Path | What |
|---|---|
| `summary.md` | Every method, test and validation, mean ± std over seeds |
| `all_results.csv` | One row per run |
| `runs/` | Raw `results.json` of every evaluation, per-joint numbers and intervals |
| `train_logs/` | Per-epoch training logs |
| `speed/speed.md`, `speed/speed.csv` | Full speed tables: encoder, full model, pipeline, memory, per-part times |
| `speed/batched_accuracy_check.json`, `speed/batched_accuracy_check_final.json` | Batch-32 vs one-at-a-time accuracy |
| `gpu_time.csv` | Measured seconds per job (72 jobs, 257 minutes). Jobs before step 1 of the narrowed plan were not logged. |
| `256/`, `384/` | Earlier result files |
| `weights/lora_{256,224}_pose_seed{0,1,2}.pt` | Final LoRA weights (28 MB each). Not in git; download them from the [weights-v1 release](https://github.com/ParkerCai/fast-body-lora/releases/tag/weights-v1) (license in `weights/README.md`). Use with `scripts/infer_3dpw.py --img_size SIZE --lora FILE --lora_merge` |

Rebuild the tables: `python scripts/summarize_results.py --results results`.
Other weights, predictions and cached data are not in this repo; the scripts write them to `~/projects/cs5100-out/`.
