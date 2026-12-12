#!/bin/bash
# Batch-32 inference on the test frames with the final models (pose-output LoRA, seed 0, merged),
# next to the one-at-a-time runs. Checks that batching keeps the accuracy, and times the whole pass.
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/common.sh"
B=32
for size in 256 224; do
    name="${size}_pose"
    [ -f "$OUT/test_${name}_batch$B/timing_stats.json" ] || timed "batched test $name" "$PY" "$HERE/infer_batched.py" \
        --data_dir "$DATA" --split test --img_size "$size" --batch "$B" --max_samples 2000 \
        --out_dir "$OUT/test_${name}_batch$B" --lora "$OUT/lora_${size}_pose_seed0/lora_best.pt" 2>&1 \
        | grep "^\[\|Error\|Traceback"
done
"$PY" "$HERE/../eval/eval_12joints.py" \
    --run A_512="$OUT/test_512/samples" --run "A_512_batch$B=$OUT/test_512_batch$B/samples" \
    --run C_256_pose="$OUT/test_lora_256_pose_seed0_merged/samples" --run "C_256_pose_batch$B=$OUT/test_256_pose_batch$B/samples" \
    --run C_224_pose="$OUT/test_lora_224_pose_seed0_merged/samples" --run "C_224_pose_batch$B=$OUT/test_224_pose_batch$B/samples" \
    --out_dir "$OUT/eval_batched_check_final" | grep "^| [ABC]_" | head -6
mkdir -p "$RESULTS/speed"
cp "$OUT/eval_batched_check_final/results.json" "$RESULTS/speed/batched_accuracy_check_final.json"
cp "$OUT/gpu_time.csv" "$RESULTS/gpu_time.csv"
ls -d "$OUT"/test_lora_2*_pose_seed0*
tail -3 "$OUT/gpu_time.csv"
echo "=== BATCHED CHECK FINAL DONE ==="
