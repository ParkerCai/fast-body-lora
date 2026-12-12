#!/bin/bash
# Accuracy of batched inference (batch 32) on the test frames, next to the one-at-a-time runs.
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/common.sh"
B=32
one() {  # name, size, [lora file]
    local extra=()
    [ -n "$3" ] && extra=(--lora "$3")
    [ -f "$OUT/test_$1_batch$B/timing_stats.json" ] || timed "batched test $1" "$PY" "$HERE/infer_batched.py" \
        --data_dir "$DATA" --split test --img_size "$2" --batch "$B" --max_samples 2000 \
        --out_dir "$OUT/test_$1_batch$B" "${extra[@]}" 2>&1 | grep "^\[\|Error\|Traceback"
}
one 512 512
one 256 256
one 256_lora 256 "$OUT/lora_256_r16_seed0/lora_best.pt"
one 224 224
"$PY" "$HERE/../eval/eval_12joints.py" \
    --run A_512="$OUT/test_512/samples" --run "A_512_batch$B=$OUT/test_512_batch$B/samples" \
    --run B_256="$OUT/test_256/samples" --run "B_256_batch$B=$OUT/test_256_batch$B/samples" \
    --run C_256_lora="$OUT/test_lora_256_r16_seed0_merged/samples" --run "C_256_lora_batch$B=$OUT/test_256_lora_batch$B/samples" \
    --run B_224="$OUT/test_224/samples" --run "B_224_batch$B=$OUT/test_224_batch$B/samples" \
    --out_dir "$OUT/eval_batched_check" | grep "^| [ABC]_" | head -8
mkdir -p "$RESULTS/speed"
cp "$OUT/eval_batched_check/results.json" "$RESULTS/speed/batched_accuracy_check.json"
echo "=== BATCHED CHECK DONE ==="
