#!/usr/bin/env bash
#
# Experiment E, first tests on the outputs of experiment D (first video):
#   1. prompts   general prompt + action per segment        -> E/prompts
#   2. anchors   all chain resets generated in one window   -> E/anchors/sheet.jpg
#   3. noblur    s001-s002 again from D's s000 with CONTEXT_BLUR=0, D's prompts
#                                                           -> E/noblur/ID/s00K
# Experiment D is only read. Finished steps are skipped when run again.
#
# Usage: bash scripts/run_exp_e_tests.sh [EXP_D_DIR] [EXP_E_DIR]
# Environment: PYTHON [python]  LORA  STEPS  (as in run_batch.sh)

set -Eeuo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
D="${1:-runs/exp_D}"; E="${2:-runs/exp_E}"
PYTHON="${PYTHON:-python}"
LORA="${LORA:-$PWD/scripts/outputs/structhuman_lora_14b_resume/lora/step-4249.safetensors}"
STEPS="${STEPS:-}"
export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-true}"

ID="$(basename "$(find "$D/work" -mindepth 1 -maxdepth 1 -type d -name '001_*' | head -1)")"
[[ -n "$ID" ]] || { echo "no 001_* video in $D/work" >&2; exit 1; }
mkdir -p "$E/prompts" "$E/anchors" "$E/noblur/$ID" "$E/logs"
FAILED=()

run() {     # run NAME CMD... : log to E/logs/NAME.log, remember failures
    local name="$1"; shift
    echo "[$(date +%H:%M)] $name ..."
    if "$@" > "$E/logs/$name.log" 2>&1 </dev/null; then return 0; fi
    echo "ERROR: $name failed, see $E/logs/$name.log" >&2
    tail -n 15 "$E/logs/$name.log" >&2
    FAILED+=("$name"); return 1
}

# 1. prompts
head -1 "$D/manifest.txt" > "$E/manifest.txt"
find "$D/segments" -name "${ID}_s*.mp4" | sort > "$E/segments.txt"
run prompts "$PYTHON" scripts/generate_prompt.py --manifest "$E/segments.txt" \
    --name-by-stem --output-dir "$E/prompts" --general-videos "$E/manifest.txt" \
    --skip-existing || true
GENERAL="$E/prompts/${ID}_general.txt"

# 2. anchor pass
if [[ -s "$E/anchors/sheet.jpg" ]]; then
    echo "anchors: exists, skipped"
elif [[ -s "$GENERAL" ]]; then
    run anchors "$PYTHON" scripts/anchor_pass.py --work_dir "$D/work/$ID" \
        --prompt_file "$GENERAL" --lora "$LORA" --out_dir "$E/anchors" \
        ${STEPS:+--steps "$STEPS"} || true
else
    echo "ERROR: no general prompt, anchor pass skipped" >&2; FAILED+=(anchors)
fi

# 3. no blur: same inputs, prompts and settings as D, except the blur
PREV="$D/work/$ID/s000/output.mp4"
for K in s001 s002; do
    W="$E/noblur/$ID/$K"
    if [[ ! -s "$W/output.mp4" ]]; then
        mkdir -p "$W"
        for sub in frames pose masks; do cp -Rn "$D/work/$ID/$K/$sub" "$W/" || true; done
        FPS="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["params"]["fps_out"])' \
            "$D/work/$ID/$K/meta.json")"
        run "noblur_$K" "$PYTHON" demo.py --input "$D/segments/${ID}_$K.mp4" \
            --variant structhuman --prompt "$(cat "$D/prompts/${ID}_$K.txt")" \
            --frame_stride 1 --num_frames 49 --fps_out "$FPS" --lora "$LORA" \
            --work_dir "$W" --output "$W/output.mp4" --resume \
            --context_frames 5 --context_video "$PREV" --context_blur 0 \
            --context_source_bg --pose_clip 4 ${STEPS:+--steps "$STEPS"} || break
    fi
    PREV="$W/output.mp4"
done

if (( ${#FAILED[@]} )); then echo "Failed: ${FAILED[*]}"; exit 1; fi
echo "Done. Look at $E/anchors/sheet.jpg first."
