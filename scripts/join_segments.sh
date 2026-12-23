#!/usr/bin/env bash
#
# Join the per-segment outputs of a run_batch.sh run into one video per input,
# without regenerating anything (step 5 of run_batch.sh on its own). Use it
# when a batch generated its segments but did not get to the joining step.
#
# For every split video ID it concatenates work/ID/sKKK/output.mp4 and
# work/ID/sKKK/conditioning.mp4 in segment order into raw/ID.mp4 and
# conditioning/ID.mp4, then copies raw/ID.mp4 to final/ID.mp4 (or interpolates
# it to SRC_FPS when INTERPOLATE=1 and SRC_FPS is set).
#
# A missing segment output stops the join for that video, except for the LAST
# segment when it has at most MAX_TAIL source frames (the 1-2 frame tails of
# older split_clips.py runs): it is skipped and the video ends that much
# earlier.
#
# Usage:
#   bash scripts/join_segments.sh OUTPUT_DIR [ID ...]
#
# Environment: DEST [OUTPUT_DIR]  MAX_TAIL [4]  INTERPOLATE [0]
#              SRC_FPS (target fps for interpolation)
#
# DEST puts raw/, conditioning/ and final/ somewhere else than OUTPUT_DIR,
# e.g. while run_batch.sh is still running on OUTPUT_DIR (it deletes a video's
# raw/conditioning/final files when it (re)starts that video):
#   DEST=~/storage/anonymised bash scripts/join_segments.sh runs/batch-01-12

set -Euo pipefail

OUTPUT_DIR="${1:?Usage: $0 OUTPUT_DIR [ID ...]}"
shift
DEST="${DEST:-$OUTPUT_DIR}"
MAX_TAIL="${MAX_TAIL:-4}"
INTERPOLATE="${INTERPOLATE:-0}"
SRC_FPS="${SRC_FPS:-}"

mkdir -p "$DEST/raw" "$DEST/conditioning" "$DEST/final"

n_frames() {
    ffprobe -v error -select_streams v:0 -count_packets \
        -show_entries stream=nb_read_packets -of csv=p=0 "$1" 2>/dev/null \
        | cut -d, -f1
}

# concat_videos OUT IN... : join same-format clips without re-encoding
concat_videos() {
    local out="$1" list f abs
    shift
    list="$(mktemp)"
    for f in "$@"; do
        abs="$(cd -- "$(dirname -- "$f")" && pwd)/$(basename -- "$f")"
        printf "file '%s'\n" "${abs//\'/\'\\\'\'}" >> "$list"
    done
    ffmpeg -nostdin -y -loglevel error -f concat -safe 0 -i "$list" -c copy "$out"
    local rc=$?
    rm -f "$list"
    return $rc
}

if (( $# > 0 )); then
    IDS=("$@")
else
    # every video that was split, started or not
    IDS=()
    while IFS= read -r f; do
        f="$(basename "$f" .mp4)"
        IDS+=("${f%_s000}")
    done < <(find "$OUTPUT_DIR/segments" -name '*_s000.mp4' | sort)
fi

FAILED=0
for ID in "${IDS[@]}"; do
    echo "=== $ID"
    OUTS=()
    CONDS=()
    OK=1
    SEGS=()
    while IFS= read -r SEG; do
        SEGS+=("$SEG")
    done < <(find "$OUTPUT_DIR/segments" -name "${ID}_s*.mp4" | sort)
    MISSING=()
    for i in "${!SEGS[@]}"; do
        SEG="${SEGS[$i]}"
        KEY="$(basename "$SEG" .mp4)"
        KEY="${KEY##*_}"                                   # sKKK
        W="$OUTPUT_DIR/work/$ID/$KEY"
        if [[ -s "$W/output.mp4" && -s "$W/conditioning.mp4" ]]; then
            OUTS+=("$W/output.mp4")
            CONDS+=("$W/conditioning.mp4")
            continue
        fi
        N="$(n_frames "$SEG")"; N="${N:-0}"
        if (( i == ${#SEGS[@]} - 1 && N <= MAX_TAIL )); then
            echo "  $KEY: last segment, $N source frame(s), no output -> skipped"
        else
            MISSING+=("$KEY")
            OK=0
        fi
    done
    if (( ${#MISSING[@]} > 0 )); then
        echo "  ERROR: no output for ${#MISSING[@]}/${#SEGS[@]} segments: ${MISSING[*]}"
    fi

    if (( ! OK || ${#OUTS[@]} == 0 )); then
        echo "  not joined"
        FAILED=$((FAILED + 1))
        continue
    fi

    RAW="$DEST/raw/$ID.mp4"
    COND="$DEST/conditioning/$ID.mp4"
    FINAL="$DEST/final/$ID.mp4"
    if ! concat_videos "$RAW" "${OUTS[@]}" || ! concat_videos "$COND" "${CONDS[@]}"; then
        echo "  ERROR: ffmpeg concat failed"
        rm -f "$RAW" "$COND"
        FAILED=$((FAILED + 1))
        continue
    fi

    if [[ "$INTERPOLATE" == "1" && -n "$SRC_FPS" ]]; then
        ffmpeg -nostdin -y -loglevel error -i "$RAW" \
            -vf "minterpolate=fps=${SRC_FPS}:mi_mode=mci:mc_mode=aobmc:vsbmc=1" \
            -c:v libx264 -crf 16 -pix_fmt yuv420p "$FINAL" \
            || { echo "  ERROR: interpolation failed"; FAILED=$((FAILED + 1)); continue; }
    else
        cp "$RAW" "$FINAL"
    fi
    echo "  ${#OUTS[@]} segments, $(n_frames "$RAW") frames -> $FINAL"
done

(( FAILED == 0 ))
