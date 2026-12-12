# LoRA weights

The six final LoRA files are attached to the
[weights-v1 release](https://github.com/ParkerCai/fast-body-lora/releases/tag/weights-v1). They are not stored in git.

| File | Input size | Seed | Test PA-MPJPE / MPJPE, mean of 3 seeds (mm) |
|---|---|---|---|
| `lora_256_pose_seed0.pt`, `seed1`, `seed2` | 256 × 256 | 0, 1, 2 | 44.5 / 63.8 |
| `lora_224_pose_seed0.pt`, `seed1`, `seed2` | 224 × 224 | 0, 1, 2 | 45.8 / 65.0 |

Each file is 28 MB and holds only the low-rank LoRA matrices (rank 16, 7,208,960 numbers) for the `attn.qkv`,
`attn.proj` and `mlp.w3` layers of the 32 encoder blocks, plus the training settings. It does not hold the base
model, and it does not hold any dataset images or labels.

## Use

You need the base model `facebook/sam-3d-body-dinov3` from Meta and the Fast SAM 3D Body code (see the main README).
Then pass a file to the inference script with the matching input size:

```bash
python scripts/infer_3dpw.py --data_dir ~/data/3DPW --split test --img_size 256 \
    --lora lora_256_pose_seed0.pt --lora_merge --out_dir out/test_256_lora
```

`--lora_merge` adds the LoRA update into the encoder weights, so the model has the same layers and speed as the
unchanged one.

## License and limits

These weights are **not** under this repo's MIT license.

- **Derivative of SAM 3D Body.** The files are a modification of Meta's SAM 3D Body model, whose encoder is DINOv3.
  They are distributed under the [SAM License](licenses/SAM_LICENSE.txt) and the
  [DINOv3 License](licenses/DINOv3_LICENSE.md). Copies of both are included here and attached to the release.
  If you pass the weights on, you must do so under the same terms and include those licenses.
- **Trained on 3DPW images.** Training used 3,000 frames from the 3DPW training split (images only, no labels).
  The [3DPW license](https://virtualhumans.mpi-inf.mpg.de/3DPW/license.html) limits the dataset to non-commercial
  scientific research. Use these weights for non-commercial research only, and cite the 3DPW paper
  (von Marcard et al., ECCV 2018) when you report results.
- **No warranty.** The weights come from a course project and are provided as they are.

## Checksums (SHA-256)

```
527d73c10098225cbd95e1c807fc039f9448f9f77e4d7dd0bc96eadbf5ace2b6  lora_256_pose_seed0.pt
cfe1de68043c8a2c1ba24830fa9f3c34c7f0f488c4be31dfdf4b6baffdc47fc1  lora_256_pose_seed1.pt
e70a33cfe0df197e29230721d8597d4c89e9823b056c87158b762d67081bbf37  lora_256_pose_seed2.pt
cfec22751a72578a76c89d37ba5a47c98e3892ba327b343218667b01ee29e29e  lora_224_pose_seed0.pt
2e92a5440b5cf086ccdc6cccf1444f463ef752902007ee8e7eb94d6e4b14a166  lora_224_pose_seed1.pt
5b498a6824e1bead2700f473ae7483cb8f54c6e01054f5995a5af2d17988145e  lora_224_pose_seed2.pt
```
