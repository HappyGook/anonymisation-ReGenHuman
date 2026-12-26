#!/usr/bin/env bash
#
# Batch anonymisation with one prompt per <=49-frame segment.
#
#   1. sample   COUNT videos from INPUT_DIR            (scripts/sample_videos.py)
#   2. split    each video into segments that give at most
#               SEGMENT_FRAMES - CONTEXT_FRAMES frames after sub-sampling; the
#               shorter tail is kept                    (scripts/split_clips.py)
#   3. prompt   one general Qwen3-VL prompt per video, then one per segment
#               (general prompt + action in the segment clip); model
#               loaded once                             (scripts/generate_prompt.py)
#   4. anonymise each segment as one clip with its own prompt, preceded by
#               the last CONTEXT_FRAMES generated frames of the segment before
#               (known frames, VACE mask 0); context + segment fit in one Wan
#               window, so demo.py does no further chunking (demo.py)
#   5. join     segment outputs (and conditioning videos) back into one video
#               per input with ffmpeg concat, then optionally interpolate
#
# The carried-over frames tie each segment to the one before, so people keep
# their appearance and motion across segment boundaries. Segments are
# therefore generated strictly in order. CONTEXT_FRAMES=0 restores fully
# independent segments.
#
# RESUME note: segments already split by a run with another CONTEXT_FRAMES
# keep their length; with too long segments demo.py stops with a window error.
# Resume such a batch with the CONTEXT_FRAMES it was split with.
#
# Usage:
#   bash scripts/run_batch.sh INPUT_DIR COUNT [OUTPUT_DIR]
#
# Environment (defaults in brackets):
#   VARIANT [structhuman]  SEED [random]  GEN_FPS [24]  STEPS [demo.py default]
#   SEGMENT_FRAMES [49]  generation window (carried-over + new frames); keep <= 49
#   CONTEXT_FRAMES [5]   frames carried over from the previous segment (0 = off;
#                        1 + 4k keeps them aligned with Wan's latent frames)
#   COLOR_ANCHOR [1.0]   pull later segments' human regions back to the first
#                        segment's colours (0 = off)
#   CONTEXT_BLUR [1.0]   Gaussian sigma on carried frames' human regions (0 = off)
#   CONTEXT_RESET [3]    start a fresh chain (no carried frames) every N segments,
#                        so artefacts cannot compound beyond N segments (0 = never)
#   CONTEXT_SOURCE_BG [1]  real background pixels in the carried frames (0 = off)
#   POSE_CLIP [4]         cut skeleton strokes more than N px outside the human
#                        mask ("off" = keep all)
#   PROMPT_MODE [shared]  shared = one general prompt per video + the action of each
#                        segment, no clothing or identity details;
#                        independent = one full caption per segment
#   INTERPOLATE [0]  KEEP_WORK [1]  RESUME [0]  LORA  PYTHON [python]
#
# Output layout (ID = <NNN>_<video-stem>, SEG = <ID>_s<KKK>):
#   manifest.txt            sampled source videos, one per line
#   segments.txt            all segment files, one per line (prompt manifest)
#   segments/SEG.mp4        source segments
#   prompts/SEG.txt         per-segment prompt
#   prompts/ID_general.txt  general prompt of the video (PROMPT_MODE=shared)
#   work/ID/sKKK/           demo.py work dir of one segment (output.mp4,
#                           conditioning.mp4, frames, masks, meta.json, ...)
#   raw/ID.mp4              joined generated video
#   conditioning/ID.mp4     joined conditioning video
#   final/ID.mp4            raw/ID.mp4, interpolated to source fps if INTERPOLATE=1
#   logs/ID.log             demo.py logs of all segments of ID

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
# Sampled frames per segment; each segment gets its own prompt. Keep <= 49 so
# demo.py generates it in a single window (no chunking inside a segment).
SEGMENT_FRAMES="${SEGMENT_FRAMES:-49}"
# Generated frames of the previous segment carried into the next one as known
# frames. New frames per segment = SEGMENT_FRAMES - CONTEXT_FRAMES.
CONTEXT_FRAMES="${CONTEXT_FRAMES:-5}"
# Counter-measures against artefacts compounding along the chain
# (regenhuman/carryover.py); demo.py defaults when unset.
COLOR_ANCHOR="${COLOR_ANCHOR:-}"
CONTEXT_BLUR="${CONTEXT_BLUR:-}"
# Every CONTEXT_RESET-th segment starts without carried frames (and a new
# colour anchor): each segment regenerates the human regions from the previous
# segment's output, so whatever goes wrong there is amplified pass after pass.
CONTEXT_RESET="${CONTEXT_RESET:-3}"
CONTEXT_SOURCE_BG="${CONTEXT_SOURCE_BG:-1}"
POSE_CLIP="${POSE_CLIP:-4}"
PROMPT_MODE="${PROMPT_MODE:-shared}"
if [[ "$PROMPT_MODE" != "shared" && "$PROMPT_MODE" != "independent" ]]; then
    echo "PROMPT_MODE must be shared or independent" >&2
    exit 1
fi
SPLIT_FRAMES=$((SEGMENT_FRAMES - CONTEXT_FRAMES))
if (( CONTEXT_FRAMES < 0 || SPLIT_FRAMES < 1 )); then
    echo "CONTEXT_FRAMES must be in [0, SEGMENT_FRAMES)" >&2
    exit 1
fi
# Set INTERPOLATE=0 to skip the ffmpeg interpolation step
INTERPOLATE="${INTERPOLATE:-0}"

PYTHON="${PYTHON:-python}"

# RESUME=1 continues an interrupted batch in the same OUTPUT_DIR: it reuses
# manifest.txt (no new random sample), existing segments and prompts, keeps
# work dirs and passes --resume to demo.py, so frames / pose / SAM3 masks /
# overlays and finished segment outputs are reused.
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
    "$OUTPUT_DIR/segments" \
    "$OUTPUT_DIR/prompts" \
    "$OUTPUT_DIR/logs" \
    "$OUTPUT_DIR/raw" \
    "$OUTPUT_DIR/final"

MANIFEST="$OUTPUT_DIR/manifest.txt"
SEG_MANIFEST="$OUTPUT_DIR/segments.txt"

# --------------------------------------------------
# Helpers
# --------------------------------------------------

# Prints "<total_frames> <fps>" for a video (fps as decimal)
probe_video() {
    local video="$1" total rate fps

    total="$(ffprobe -v error -select_streams v:0 -count_packets \
        -show_entries stream=nb_read_packets -of csv=p=0 "$video")"
    # avg_frame_rate (frames / duration), not r_frame_rate: camera recordings
    # with variable frame rate report a doubled r_frame_rate (48 for 24 fps),
    # which would double the stride and speed the output up
    rate="$(ffprobe -v error -select_streams v:0 \
        -show_entries stream=avg_frame_rate -of csv=p=0 "$video")"
    if [[ -z "$rate" || "$rate" == "0/0" ]]; then
        rate="$(ffprobe -v error -select_streams v:0 \
            -show_entries stream=r_frame_rate -of csv=p=0 "$video")"
    fi

    fps="$(awk -F/ -v r="$rate" 'BEGIN{split(r,a,"/"); print (a[2]>0 ? a[1]/a[2] : a[1])}')"

    if [[ -z "$total" || "$total" -le 0 || -z "$fps" ]]; then
        return 1
    fi
    echo "$total $fps"
}

# Frame stride that brings a source fps down to GEN_FPS (>= 1)
gen_stride() {
    awk -v f="$1" -v t="$GEN_FPS" 'BEGIN{s=int(f/t+0.5); if(s<1)s=1; print s}'
}

# concat_videos OUT IN... : join same-format clips without re-encoding
concat_videos() {
    local out="$1" list
    shift
    list="$(mktemp)"
    local f abs
    for f in "$@"; do
        # concat resolves relative paths against the list file: use absolute ones
        abs="$(cd -- "$(dirname -- "$f")" && pwd)/$(basename -- "$f")"
        printf "file '%s'\n" "${abs//\'/\'\\\'\'}" >> "$list"
    done
    if ffmpeg -nostdin -y -loglevel error -f concat -safe 0 -i "$list" -c copy "$out"; then
        rm -f "$list"; return 0
    fi
    rm -f "$list"; return 1
}

# --------------------------------------------------
# 1. Sample videos
# --------------------------------------------------

if [[ "$RESUME" == "1" && -s "$MANIFEST" ]]; then
    echo "RESUME=1: reusing the videos in $MANIFEST"
else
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
fi

echo "Selected videos:"
cat "$MANIFEST"

# --------------------------------------------------
# 2. Split every video into segments of SEGMENT_FRAMES * stride source
#    frames (CPU only). The stride is the one ReGenHuman will sample with,
#    so each segment gives <= SEGMENT_FRAMES generated frames.
# --------------------------------------------------

echo
echo "Splitting videos into segments of <= $SPLIT_FRAMES generated frames (+ $CONTEXT_FRAMES carried over) ..."

: > "$SEG_MANIFEST"
INDEX=0
while IFS= read -r -u 3 VIDEO || [[ -n "$VIDEO" ]]; do
    [[ -z "$VIDEO" ]] && continue
    INDEX=$((INDEX + 1))
    NAME="$(basename "$VIDEO")"
    ID="$(printf '%03d_%s' "$INDEX" "${NAME%.*}")"

    if [[ "$RESUME" != "1" ]]; then
        rm -f "$OUTPUT_DIR/segments/${ID}"_s*.mp4
    fi

    if ! read -r _ SRC_FPS < <(probe_video "$VIDEO" </dev/null); then
        echo "WARNING: could not probe $VIDEO, not splitting it"
        continue
    fi
    if ! "$PYTHON" scripts/split_clips.py \
        --input "$VIDEO" \
        --out_dir "$OUTPUT_DIR/segments" \
        --stride "$(gen_stride "$SRC_FPS")" \
        --num_frames "$SPLIT_FRAMES" \
        --keep_tail \
        --name "$ID" </dev/null; then
        echo "WARNING: splitting failed for $VIDEO"
        rm -f "$OUTPUT_DIR/segments/${ID}"_s*.mp4
        continue
    fi
    find "$OUTPUT_DIR/segments" -name "${ID}_s*.mp4" | sort >> "$SEG_MANIFEST"
done 3< "$MANIFEST"

echo "Segments: $(grep -c . "$SEG_MANIFEST" || true)"

# --------------------------------------------------
# 3. Generate one prompt per segment (model loaded once).
#    The process exits afterwards, freeing the GPU for ReGenHuman.
# --------------------------------------------------

echo
echo "Generating prompts with Qwen3-VL ..."

PROMPT_LOG="$OUTPUT_DIR/logs/prompt_generation.log"

PROMPT_ARGS=(
    --manifest "$SEG_MANIFEST"
    --name-by-stem
    --output-dir "$OUTPUT_DIR/prompts"
)
if [[ "$PROMPT_MODE" == "shared" ]]; then
    PROMPT_ARGS+=(--general-videos "$MANIFEST")
else
    PROMPT_ARGS+=(--style-reference assets/examples/sample_caption.txt)
fi
if [[ "$RESUME" == "1" ]]; then
    PROMPT_ARGS+=(--skip-existing)
fi

if ! "$PYTHON" scripts/generate_prompt.py "${PROMPT_ARGS[@]}" \
    >> "$PROMPT_LOG" 2>&1; then
    echo "WARNING: some prompts failed, see $PROMPT_LOG"
    tail -n 20 "$PROMPT_LOG"
fi

# --------------------------------------------------
# 4.+5. Run ReGenHuman on each segment, then join the segments per video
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

    LOG_FILE="$OUTPUT_DIR/logs/$ID.log"
    RAW_OUT="$OUTPUT_DIR/raw/$ID.mp4"
    FINAL_OUT="$OUTPUT_DIR/final/$ID.mp4"
    WORK_DIR="$OUTPUT_DIR/work/$ID"
    COND_OUT="$OUTPUT_DIR/conditioning/$ID.mp4"

    echo
    echo "=================================================="
    echo "[$INDEX/$EXPECTED] ReGenHuman: $VIDEO"
    echo "=================================================="

    # ---- derive frame settings from the video itself ----
    if ! read -r TOTAL_FRAMES SRC_FPS < <(probe_video "$VIDEO" </dev/null); then
        echo "ERROR: could not probe $VIDEO with ffprobe"
        FAILED=$((FAILED + 1)); FAILED_LIST+=("$ID")
        continue
    fi

    STRIDE="$(gen_stride "$SRC_FPS")"
    FPS_OUT="$(awk -v f="$SRC_FPS" -v s="$STRIDE" 'BEGIN{printf "%.4f", f/s}')"

    SEGMENTS=()
    while IFS= read -r SEG; do
        SEGMENTS+=("$SEG")
    done < <(find "$OUTPUT_DIR/segments" -name "${ID}_s*.mp4" | sort)

    echo "Source: $TOTAL_FRAMES frames @ ${SRC_FPS} fps"
    echo "Using : stride=$STRIDE, ${#SEGMENTS[@]} segment(s) of <= $SPLIT_FRAMES frames (+ $CONTEXT_FRAMES carried over), fps_out=$FPS_OUT"

    if (( ${#SEGMENTS[@]} == 0 )); then
        echo "ERROR: no segments for $VIDEO (splitting failed)"
        FAILED=$((FAILED + 1)); FAILED_LIST+=("$ID")
        continue
    fi

    rm -f "$RAW_OUT" "$FINAL_OUT" "$COND_OUT"
    if [[ "$RESUME" != "1" ]]; then
        rm -rf "$WORK_DIR"
    fi
    : > "$LOG_FILE"

    # ---- anonymise each segment with its own prompt ----
    SEG_OUTS=()
    SEG_CONDS=()
    SEG_FAILED=0
    PREV_PROMPT_FILE=""
    PREV_OUT=""         # generated output of the previous segment (carry-over)
    CHAIN_REGEN=0       # a segment was regenerated: later ones must follow
    SEG_IDX=-1
    for SEG in "${SEGMENTS[@]}"; do
        SEG_IDX=$((SEG_IDX + 1))
        if (( CONTEXT_RESET > 0 && SEG_IDX > 0 && SEG_IDX % CONTEXT_RESET == 0 )); then
            PREV_OUT=""     # chain reset: this segment starts from scratch
        fi
        SEG_STEM="$(basename "$SEG" .mp4)"
        SEG_KEY="${SEG_STEM##*_}"                       # sKKK
        SEG_WORK="$WORK_DIR/$SEG_KEY"
        SEG_OUT="$SEG_WORK/output.mp4"
        PROMPT_FILE="$OUTPUT_DIR/prompts/$SEG_STEM.txt"

        echo "--- segment $SEG_KEY ---"
        echo "=== segment $SEG_KEY: $SEG ===" >> "$LOG_FILE"

        if [[ ! -s "$PROMPT_FILE" ]]; then
            if [[ -z "$PREV_PROMPT_FILE" ]]; then
                echo "ERROR: no prompt for $SEG (generation failed)"
                SEG_FAILED=1; break
            fi
            # Same scene as the segment before: reuse its prompt rather than
            # losing the whole video to one failed caption.
            echo "WARNING: no prompt for $SEG_KEY, reusing $(basename "$PREV_PROMPT_FILE")"
            PROMPT_FILE="$PREV_PROMPT_FILE"
        fi
        PREV_PROMPT_FILE="$PROMPT_FILE"
        echo "Prompt:"
        cat "$PROMPT_FILE"

        # RESUME=1: a segment whose output already exists is not regenerated,
        # unless a segment before it was (its carried-over frames changed)
        if [[ "$RESUME" == "1" && "$CHAIN_REGEN" == "0" \
              && -s "$SEG_OUT" && -s "$SEG_WORK/conditioning.mp4" ]]; then
            echo "Reusing existing $SEG_OUT"
        else
            DEMO_ARGS=(
                --input "$SEG"
                --variant "$VARIANT"
                --prompt "$(cat "$PROMPT_FILE")"
                --frame_stride "$STRIDE"
                --num_frames "$SEGMENT_FRAMES"
                --fps_out "$FPS_OUT"
                --lora "$LORA"
                --work_dir "$SEG_WORK"
                --output "$SEG_OUT"
            )
            if [[ -n "$STEPS" ]]; then
                DEMO_ARGS+=(--steps "$STEPS")
            fi
            if [[ "$RESUME" == "1" ]]; then
                DEMO_ARGS+=(--resume)
            fi
            # --context_frames also for the first segment: it sets how many
            # final frames are kept as the lossless tail the next one reads
            DEMO_ARGS+=(--context_frames "$CONTEXT_FRAMES")
            if [[ -n "$PREV_OUT" && "$CONTEXT_FRAMES" -gt 0 ]]; then
                DEMO_ARGS+=(--context_video "$PREV_OUT")
            fi
            if [[ -n "$COLOR_ANCHOR" ]]; then
                DEMO_ARGS+=(--color_anchor_strength "$COLOR_ANCHOR")
            fi
            if [[ -n "$CONTEXT_BLUR" ]]; then
                DEMO_ARGS+=(--context_blur "$CONTEXT_BLUR")
            fi
            if [[ "$CONTEXT_SOURCE_BG" == "1" ]]; then
                DEMO_ARGS+=(--context_source_bg)
            fi
            if [[ "$POSE_CLIP" != "off" ]]; then
                DEMO_ARGS+=(--pose_clip "$POSE_CLIP")
            fi
            CHAIN_REGEN=1

            if ! "$PYTHON" demo.py "${DEMO_ARGS[@]}" >> "$LOG_FILE" 2>&1 </dev/null; then
                echo "ERROR: ReGenHuman failed for $SEG"
                tail -n 50 "$LOG_FILE"
                SEG_FAILED=1; break
            fi
        fi

        if [[ ! -s "$SEG_WORK/conditioning.mp4" ]]; then
            echo "ERROR: $SEG_WORK/conditioning.mp4 missing for $SEG"
            SEG_FAILED=1; break
        fi
        SEG_OUTS+=("$SEG_OUT")
        SEG_CONDS+=("$SEG_WORK/conditioning.mp4")
        PREV_OUT="$SEG_OUT"

        if [[ "$KEEP_WORK" != "1" ]]; then
            rm -rf "$SEG_WORK/frames" "$SEG_WORK/pose" "$SEG_WORK/depth" "$SEG_WORK/overlay"
        fi
    done

    if (( SEG_FAILED )); then
        FAILED=$((FAILED + 1)); FAILED_LIST+=("$ID")
        continue
    fi

    # ---- join segments back into one video ----
    if ! concat_videos "$RAW_OUT" "${SEG_OUTS[@]}" >> "$LOG_FILE" 2>&1 \
        || ! concat_videos "$COND_OUT" "${SEG_CONDS[@]}" >> "$LOG_FILE" 2>&1; then
        echo "ERROR: joining segments failed for $VIDEO (see $LOG_FILE)"
        rm -f "$RAW_OUT" "$COND_OUT"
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