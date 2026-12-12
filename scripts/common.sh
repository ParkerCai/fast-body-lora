# Shared settings for the pipeline scripts. Source it:  . "$HERE/common.sh"
PY="${PY:-$HOME/miniconda3/envs/fast_sam_3d_body/bin/python}"
DATA="${DATA:-$HOME/data/3DPW}"
OUT="${OUT:-$HOME/projects/cs5100-out}"
LOG="${LOG:-$HOME/projects/fast-sam-3d-body/logs}"
RESULTS="$HERE/../results"
NOISE="Warning\|warnings.warn\|missing keys\|Fetching\|Ignored kwargs\|do not match\|^$"
mkdir -p "$OUT" "$LOG"

# timed NAME command...   Runs the command and appends its wall-clock seconds to gpu_time.csv.
timed() {
    local name="$1"; shift
    local t0=$SECONDS
    "$@"
    local rc=$?
    [ -f "$OUT/gpu_time.csv" ] || echo "finished,job,seconds,exit_code" > "$OUT/gpu_time.csv"
    echo "$(date -Iseconds),$name,$((SECONDS - t0)),$rc" >> "$OUT/gpu_time.csv"
    return $rc
}
