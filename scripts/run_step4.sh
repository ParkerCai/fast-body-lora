#!/bin/bash
# Step 4: the method picked on validation (encoder LoRA r16, pose-output distillation, 3,000 frames,
# 10 epochs) at 256 and 224, three seeds each, scored once on the test frames.
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/common.sh"
for size in 256 224; do
    for seed in 0 1 2; do
        TEST=1 bash "$HERE/run_distill.sh" "$size" "$seed" pose --w_feat 0 --w_kp 1 --w_pa 1 \
            || echo "!!! pose $size seed $seed failed"
    done
done
"$PY" "$HERE/summarize_results.py" --results "$RESULTS" | sed -n '/## Test/,/## Validation/p'
echo "=== STEP 4 DONE ==="
