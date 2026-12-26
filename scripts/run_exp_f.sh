#!/usr/bin/env bash
#
# Experiment F: segments in groups of 3, each group tied to the shared anchors of
# experiment E at both ends. First video only; D and E are only read.
#
#   first segment of a group   starts from its anchor (known start)
#   middle segment             continues from the segment before
#   last segment of a group    also ends on the next group's anchor (known end)
#
# Usage: bash scripts/run_exp_f.sh [EXP_D_DIR] [EXP_E_DIR] [EXP_F_DIR]
# Environment:
#   SEGMENTS [6]   how many segments from the start; 0 = all. Run again with a
#                  higher number to continue, finished segments are kept.
#   PYTHON [python]  LORA  STEPS  (as in run_batch.sh)
#
# Output: F/final/ID_NNseg.mp4          joined, joins softened (smooth_joins.py)
#         F/final/ID_NNseg_raw.mp4      joined as generated
#         F/final/ID_NNseg_D_vs_F.mp4   experiment D left, F right

set -Eeuo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
D="${1:-runs/exp_D}"; E="${2:-runs/exp_E}"; F="${3:-runs/exp_F}"
SEGMENTS="${SEGMENTS:-6}"
PYTHON="${PYTHON:-python}"
LORA="${LORA:-$PWD/scripts/outputs/structhuman_lora_14b_resume/lora/step-4249.safetensors}"
STEPS="${STEPS:-}"
export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-true}"

ID="$(basename "$(find "$D/work" -mindepth 1 -maxdepth 1 -type d -name '001_*' | head -1)")"
[[ -n "$ID" ]] || { echo "no 001_* video in $D/work" >&2; exit 1; }
mkdir -p "$F/work/$ID" "$F/logs" "$F/final"
json() { "$PYTHON" -c 'import json,sys; d=json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."): d=d[k]
print(d)' "$1" "$2"; }

RESET="$(json "$E/anchors/anchors.json" reset)"
SEGS=()
while IFS= read -r d; do SEGS+=("$(basename "$d")"); done \
    < <(find "$D/work/$ID" -mindepth 1 -maxdepth 1 -type d -name 's[0-9][0-9][0-9]' | sort)
if (( SEGMENTS > 0 && SEGMENTS < ${#SEGS[@]} )); then SEGS=("${SEGS[@]:0:SEGMENTS}"); fi

if [[ ! -d "$F/tails/s000" ]]; then
    "$PYTHON" scripts/prepare_anchor_tails.py --anchors_dir "$E/anchors" \
        --work_dir "$D/work/$ID" --out_dir "$F/tails" | tee "$F/logs/tails.log"
fi

PREV=""; REGEN=0; OUTS=(); D_OUTS=()
for i in "${!SEGS[@]}"; do
    K="${SEGS[$i]}"; W="$F/work/$ID/$K"; NEXT="$(printf 's%03d' $((i + 1)))"
    if (( i % RESET == 0 )); then START="$F/tails/$K/output.mp4"; REGEN=0; else START="$PREV"; fi
    END_ARGS=()
    if (( (i + 1) % RESET == 0 )) && [[ -d "$F/tails/$NEXT/output_tail" ]]; then
        END_ARGS=(--end_context "$F/tails/$NEXT/output.mp4")
    fi
    if (( REGEN == 0 )) && [[ -s "$W/output.mp4" && -s "$W/meta.json" ]]; then
        echo "$K: exists, kept"
    else
        REGEN=1     # later segments of this group continue from this one
        echo "[$(date +%H:%M)] $K: start ${START#"$F/"}${END_ARGS[1]:+, end ${END_ARGS[1]#"$F/"}}"
        mkdir -p "$W"
        for sub in frames pose masks; do [[ -d "$W/$sub" ]] || cp -R "$D/work/$ID/$K/$sub" "$W/"; done
        if ! "$PYTHON" demo.py --input "$D/segments/${ID}_$K.mp4" --variant structhuman \
            --frame_stride 1 --num_frames 49 --fps_out "$(json "$D/work/$ID/$K/meta.json" params.fps_out)" \
            --lora "$LORA" --work_dir "$W" --output "$W/output.mp4" --resume \
            --context_frames 5 --context_video "$START" ${END_ARGS[@]+"${END_ARGS[@]}"} \
            --context_blur 0 --context_source_bg --pose_clip 4 ${STEPS:+--steps "$STEPS"} \
            --prompt "$(cat "$E/prompts/${ID}_$K.txt")" \
            > "$F/logs/$K.log" 2>&1 </dev/null; then
            echo "ERROR: $K failed, see $F/logs/$K.log" >&2
            tail -n 20 "$F/logs/$K.log" >&2
            exit 1
        fi
    fi
    PREV="$W/output.mp4"; OUTS+=("$PREV"); D_OUTS+=("$D/work/$ID/$K/output.mp4")
done

join() {    # join OUT IN...
    local out="$1" list f; shift
    list="$(mktemp)"
    for f in "$@"; do printf "file '%s'\n" "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")" >> "$list"; done
    ffmpeg -nostdin -y -loglevel error -f concat -safe 0 -i "$list" -c copy "$out"
    rm -f "$list"
}
OUT="$F/final/${ID}_$(printf '%02d' ${#OUTS[@]})seg"
join "${OUT}_raw.mp4" "${OUTS[@]}"
"$PYTHON" scripts/smooth_joins.py --work_dir "$F/work/$ID" --segments "${#OUTS[@]}" --out "$OUT.mp4"
join "$F/final/.d.mp4" "${D_OUTS[@]}"
ffmpeg -nostdin -y -loglevel error -i "$F/final/.d.mp4" -i "$OUT.mp4" -filter_complex hstack \
    -c:v libx264 -crf 16 -pix_fmt yuv420p "${OUT}_D_vs_F.mp4"
rm -f "$F/final/.d.mp4"
echo "Done: $OUT.mp4 and ${OUT}_D_vs_F.mp4"
