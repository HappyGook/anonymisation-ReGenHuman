#!/usr/bin/env bash

set -Eeuo pipefail

# --------------------------------------------------
# Configuration
# --------------------------------------------------

INPUT_DIR="${1:?Usage: $0 INPUT_DIR COUNT [OUTPUT_DIR]}"
COUNT="${2:?Usage: $0 INPUT_DIR COUNT [OUTPUT_DIR]}"

OUTPUT_DIR="${3:-runs/batch_01}"
VARIANT="${VARIANT:-structhuman}"
SEED="${SEED:-}"

INDEX=0
FAILED=0
KEEP_WORK="${KEEP_WORK:-1}"

# Rate at which ReGenHuman generates (source frames are sub-sampled to this).
# 8 fps = stride 3 for 24 fps sources. Output is interpolated back to source fps.
GEN_FPS="${GEN_FPS:-24}"
# Optional override for diffusion steps (empty = demo.py default)
STEPS="${STEPS:-}"
# Set INTERPOLATE=0 to skip the ffmpeg interpolation step
INTERPOLATE="${INTERPOLATE:-0}"

PYTHON="${PYTHON:-python}"

# RESUME=1 keeps existing work dirs and passes --resume to demo.py, so frames /
# pose / SAM3 masks / overlays from a previous (failed) run are reused.
RESUME="${RESUME:-0}"

# Wan weights are already in models/: don't let DiffSynth hit the ModelScope
# API on every run (it lists the repo even when cached -> 403 rate limit).
# Set DIFFSYNTH_SKIP_DOWNLOAD=false for the very first download.
export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-true}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
LORA="${LORA:-$PROJECT_DIR/scripts/outputs/structhuman_lora_14b_resume/lora/step-4249.safetensors}"

cd "$PROJECT_DIR"

# --------------------------------------------------
# Directories
# --------------------------------------------------

mkdir -p "$OUTPUT_DIR/work" "$OUTPUT_DIR/conditioning"

mkdir -p \
    "$OUTPUT_DIR/prompts" \
    "$OUTPUT_DIR/logs" \
    "$OUTPUT_DIR/raw" \
    "$OUTPUT_DIR/final"

MANIFEST="$OUTPUT_DIR/manifest.txt"

# --------------------------------------------------
# Helpers
# --------------------------------------------------

# Prints "<total_frames> <fps>" for a video (fps as decimal)
probe_video() {
    local video="$1" total rate fps

    total="$(ffprobe -v error -select_streams v:0 -count_packets \
        -show_entries stream=nb_read_packets -of csv=p=0 "$video")"
    rate="$(ffprobe -v error -select_streams v:0 \
        -show_entries stream=r_frame_rate -of csv=p=0 "$video")"

    fps="$(awk -F/ -v r="$rate" 'BEGIN{split(r,a,"/"); print (a[2]>0 ? a[1]/a[2] : a[1])}')"

    if [[ -z "$total" || "$total" -le 0 || -z "$fps" ]]; then
        return 1
    fi
    echo "$total $fps"
}

# --------------------------------------------------
# 1. Sample videos
# --------------------------------------------------

echo "Sampling $COUNT videos from: $INPUT_DIR"

SAMPLER_ARGS=(
    --input-dir "$INPUT_DIR"
    --count "$COUNT"
)

if [[ -n "$SEED" ]]; then
    SAMPLER_ARGS+=(--seed "$SEED")
fi

"$PYTHON" scripts/sample_videos.py \
    "${SAMPLER_ARGS[@]}" > "$MANIFEST"

echo "Selected videos:"
cat "$MANIFEST"

# --------------------------------------------------
# 2. Generate prompts for ALL videos (model loaded once).
#    The process exits afterwards, freeing the GPU for ReGenHuman.
# --------------------------------------------------

echo
echo "Generating prompts with Qwen3-VL ..."

PROMPT_LOG="$OUTPUT_DIR/logs/prompt_generation.log"

if ! "$PYTHON" scripts/generate_prompt.py \
    --manifest "$MANIFEST" \
    --output-dir "$OUTPUT_DIR/prompts" \
    --style-reference assets/examples/sample_caption.txt \
    > "$PROMPT_LOG" 2>&1; then
    echo "WARNING: some prompts failed, see $PROMPT_LOG"
    tail -n 20 "$PROMPT_LOG"
fi

# --------------------------------------------------
# 3. Run ReGenHuman on each video
# --------------------------------------------------

INDEX=0
FAILED=0

EXPECTED="$(grep -c . "$MANIFEST" || true)"
declare -a FAILED_LIST=()

while IFS= read -r -u 3 VIDEO || [[ -n "$VIDEO" ]]; do
    [[ -z "$VIDEO" ]] && continue

    INDEX=$((INDEX + 1))

    NAME="$(basename "$VIDEO")"
    STEM="${NAME%.*}"
    ID="$(printf '%03d_%s' "$INDEX" "$STEM")"

    PROMPT_FILE="$OUTPUT_DIR/prompts/$ID.txt"
    LOG_FILE="$OUTPUT_DIR/logs/$ID.log"
    RAW_OUT="$OUTPUT_DIR/raw/$ID.mp4"
    FINAL_OUT="$OUTPUT_DIR/final/$ID.mp4"
    WORK_DIR="$OUTPUT_DIR/work/$ID"
    COND_OUT="$OUTPUT_DIR/conditioning/$ID.mp4"

    echo
    echo "=================================================="
    echo "[$INDEX/$EXPECTED] ReGenHuman: $VIDEO"
    echo "=================================================="

    if [[ ! -s "$PROMPT_FILE" ]]; then
        echo "ERROR: no prompt for $VIDEO (generation failed)"
        FAILED=$((FAILED + 1)); FAILED_LIST+=("$ID")
        continue
    fi

    # ---- derive frame settings from the video itself ----
    if ! read -r TOTAL_FRAMES SRC_FPS < <(probe_video "$VIDEO" </dev/null); then
        echo "ERROR: could not probe $VIDEO with ffprobe"
        FAILED=$((FAILED + 1)); FAILED_LIST+=("$ID")
        continue
    fi

    STRIDE="$(awk -v f="$SRC_FPS" -v t="$GEN_FPS" \
        'BEGIN{s=int(f/t+0.5); if(s<1)s=1; print s}')"
    NUM_FRAMES=$(( (TOTAL_FRAMES + STRIDE - 1) / STRIDE ))   # ceil
    FPS_OUT="$(awk -v f="$SRC_FPS" -v s="$STRIDE" 'BEGIN{printf "%.4f", f/s}')"

    echo "Source: $TOTAL_FRAMES frames @ ${SRC_FPS} fps"
    echo "Using : stride=$STRIDE, num_frames=$NUM_FRAMES, fps_out=$FPS_OUT"

    echo "Prompt:"
    cat "$PROMPT_FILE"

    if [[ "$RESUME" == "1" ]]; then
        rm -f "$RAW_OUT" "$FINAL_OUT" "$COND_OUT"
    else
        rm -rf "$WORK_DIR" "$RAW_OUT" "$FINAL_OUT" "$COND_OUT"
    fi
    DEMO_ARGS=(
        --input "$VIDEO"
        --variant "$VARIANT"
        --prompt "$(cat "$PROMPT_FILE")"
        --frame_stride "$STRIDE"
        --num_frames "$NUM_FRAMES"
        --fps_out "$FPS_OUT"
        --lora "$LORA"
        --work_dir "$WORK_DIR"
        --output "$RAW_OUT"
    )
    if [[ -n "$STEPS" ]]; then
        DEMO_ARGS+=(--steps "$STEPS")
    fi
    if [[ "$RESUME" == "1" ]]; then
        DEMO_ARGS+=(--resume)
    fi

    if ! "$PYTHON" demo.py "${DEMO_ARGS[@]}" > "$LOG_FILE" 2>&1 </dev/null; then
        echo "ERROR: ReGenHuman failed for $VIDEO"
        tail -n 50 "$LOG_FILE"
        FAILED=$((FAILED + 1)); FAILED_LIST+=("$ID")
        continue
    fi

    if [[ -s "$WORK_DIR/conditioning.mp4" ]]; then
        cp "$WORK_DIR/conditioning.mp4" "$COND_OUT"
    else
        echo "ERROR: $WORK_DIR/conditioning.mp4 missing for $VIDEO"
        FAILED=$((FAILED + 1)); FAILED_LIST+=("$ID")
        continue
    fi

    # interpolate only if frames were actually subsampled
    if [[ "$INTERPOLATE" == "1" && "$STRIDE" -gt 1 ]]; then
        if ! ffmpeg -nostdin -y -loglevel error -i "$RAW_OUT" \
            -vf "minterpolate=fps=${SRC_FPS}:mi_mode=mci:mc_mode=aobmc:vsbmc=1" \
            -c:v libx264 -crf 16 -pix_fmt yuv420p "$FINAL_OUT" \
            >> "$LOG_FILE" 2>&1 </dev/null; then
            echo "ERROR: interpolation failed for $VIDEO (raw output kept: $RAW_OUT)"
            FAILED=$((FAILED + 1)); FAILED_LIST+=("$ID")
            continue
        fi
    else
        cp "$RAW_OUT" "$FINAL_OUT"
    fi
    if [[ "$KEEP_WORK" != "1" ]]; then
        rm -rf "$WORK_DIR/frames" "$WORK_DIR/pose" "$WORK_DIR/depth" "$WORK_DIR/overlay"
    fi

    echo "Successfully processed: $VIDEO"

done 3< "$MANIFEST"

# --------------------------------------------------
# Verification + summary
# --------------------------------------------------

N_RAW="$(find "$OUTPUT_DIR/raw" -name '*.mp4' | wc -l)"
N_COND="$(find "$OUTPUT_DIR/conditioning" -name '*.mp4' | wc -l)"
N_FINAL="$(find "$OUTPUT_DIR/final" -name '*.mp4' | wc -l)"

echo
echo "=================================================="
echo "Batch completed."
echo "Requested:        $COUNT"
echo "In manifest:      $EXPECTED"
echo "Processed:        $INDEX"
echo "raw / cond / final: $N_RAW / $N_COND / $N_FINAL"
echo "Failures:         $FAILED"
if (( FAILED > 0 )); then
    echo "Failed IDs:       ${FAILED_LIST[*]}"
fi
echo "Output directory: $OUTPUT_DIR"
echo "=================================================="

if (( INDEX != EXPECTED || N_RAW != EXPECTED || N_COND != EXPECTED || FAILED > 0 )); then
    exit 1
fi