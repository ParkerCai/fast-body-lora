#!/bin/bash
# Encoder LoRA with feature distillation for one reduced size and seed:
# save features if missing, train, score on validation, then score once on test (LoRA merged).
# Usage: run_lora.sh SIZE SEED [TAG] [extra train_lora.py arguments]
# Needs test_512, validation_512, test_SIZE and validation_SIZE runs to exist.
SIZE="$1"
SEED="${2:-0}"
TAG="${3:-r16}"
EXTRA=("${@:4}")
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/common.sh"
RUN="lora_${SIZE}_${TAG}_seed$SEED"
F="$OUT/feats_$SIZE"

cache() {  # split, frames
    [ -f "$F/$1/meta_inputs.json" ] && [ -f "$F/$1/target.npy" ] && return 0
    echo "--- save features: $1 at $SIZE"
    timed "features $SIZE $1" "$PY" "$HERE/cache_features.py" --data_dir "$DATA" --split "$1" \
        --max_samples "$2" --size "$SIZE" --out_dir "$F/$1" > "$LOG/feats_${SIZE}_$1.log" 2>&1 \
        || { echo "FEATURES FAILED"; grep -v "$NOISE" "$LOG/feats_${SIZE}_$1.log" | tail -15; exit 1; }
}
cache validation 1000
cache train 3000

if [ ! -f "$OUT/$RUN/lora_best.pt" ] || [ ! -f "$OUT/$RUN/train_log.json" ]; then
    echo "--- train $RUN ${EXTRA[*]}"
    timed "$RUN train" "$PY" "$HERE/train_lora.py" --feats "$F" --out_dir "$OUT/$RUN" --seed "$SEED" \
        "${EXTRA[@]}" > "$LOG/$RUN.log" 2>&1 \
        || { echo "TRAINING FAILED"; grep -v "$NOISE" "$LOG/$RUN.log" | tail -15; exit 2; }
    grep -v "$NOISE" "$LOG/$RUN.log" | grep -v "^epoch" | tail -4
    grep "^epoch" "$LOG/$RUN.log" | tail -2
fi

infer() {  # split, frames, output directory
    [ -f "$3/timing_stats.json" ] && return 0
    timed "$RUN infer $1" "$PY" "$HERE/infer_3dpw.py" --data_dir "$DATA" --split "$1" --img_size "$SIZE" \
        --max_samples "$2" --lora "$OUT/$RUN/lora_best.pt" --lora_merge --out_dir "$3" > "$LOG/${RUN}_$1.log" 2>&1 \
        || { echo "INFERENCE FAILED ($1)"; grep -v "$NOISE" "$LOG/${RUN}_$1.log" | tail -15; exit 3; }
}

echo "--- validation: $RUN"
infer validation 1000 "$OUT/val_$RUN"
"$PY" "$HERE/../eval/eval_12joints.py" --run A_512="$OUT/validation_512/samples" \
    --run "B_$SIZE=$OUT/validation_$SIZE/samples" --run "C_$RUN=$OUT/val_$RUN/samples" \
    --out_dir "$OUT/eval_val_$RUN" | grep "^| [ABC]_\|recovered" | head -5

echo "--- test: $RUN"
infer test 2000 "$OUT/test_${RUN}_merged"
"$PY" "$HERE/../eval/eval_12joints.py" --run A_512="$OUT/test_512/samples" \
    --run "B_$SIZE=$OUT/test_$SIZE/samples" --run "C_$RUN=$OUT/test_${RUN}_merged/samples" \
    --out_dir "$OUT/eval_test_$RUN" | grep "^| [ABC]_\|recovered" | head -5
echo "=== $RUN DONE ==="
