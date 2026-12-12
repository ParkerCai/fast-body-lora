#!/bin/bash
# Step 1: LoRA (rank 16, feature distillation) at 224, two more LoRA seeds at 256,
# and two more head-only seeds at 256 and 224.
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/common.sh"

# The first 256 LoRA run was made before runs were named by seed. Point the seed-0 names at it.
link() { [ -e "$OUT/$2" ] || ln -s "$OUT/$1" "$OUT/$2"; }
link lora_256_r16 lora_256_r16_seed0
link val_lora_256_r16 val_lora_256_r16_seed0
link eval_val_lora_256_r16 eval_val_lora_256_r16_seed0
link test_lora_256_r16_merged test_lora_256_r16_seed0_merged
link eval_test_lora_256_r16_merged eval_test_lora_256_r16_seed0

bash "$HERE/run_lora.sh" 224 0 || echo "!!! lora 224 seed 0 failed"
bash "$HERE/run_lora.sh" 256 1 || echo "!!! lora 256 seed 1 failed"
bash "$HERE/run_lora.sh" 256 2 || echo "!!! lora 256 seed 2 failed"

for size in 256 224; do
    for seed in 1 2; do
        echo "--- head-only at $size, seed $seed"
        timed "head_only $size seed$seed" bash "$HERE/run_size.sh" "$size" "$seed" 2>&1 \
            | grep "^best epoch\|^| [ABC]_\|recovered\|failed\|Error"
    done
done
echo "=== STEP 1 DONE ==="
cat "$OUT/gpu_time.csv"
