#!/usr/bin/env python3
"""Experiment E, step 1: generate the people at all chain resets in one pass.

Every CONTEXT_RESET segments run_batch.sh starts a fresh chain, and the people
change there. This script puts frame 0 and the 4 source frames before each reset
into ONE generation window, to test whether the people then stay the same across
the whole video. 1 + 4k frames match Wan's latent groups, so every reset gets
exactly one latent frame.

It reuses the conditioning (overlay/) of a finished run:

    python scripts/anchor_pass.py --work_dir runs/exp_D/work/ID \\
        --prompt_file runs/exp_E/prompts/ID_general.txt \\
        --lora LORA.safetensors --out_dir runs/exp_E/anchors

Output: sheet.jpg (one frame per anchor: look at this first), anchors.mp4,
frames/<video frame>.png and anchors.json.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

GROUP = 4       # video frames per latent frame after the first
WINDOW = 49


def select_anchors(lengths: list[int], reset: int) -> dict[int, list[int]]:
    """{reset segment: indices of the GROUP video frames before it}."""
    if reset < 1:
        raise ValueError("reset must be >= 1")
    anchors = {}
    for seg in range(reset, len(lengths), reset):
        start = sum(lengths[:seg])
        if start <= GROUP:
            raise ValueError(f"fewer than {GROUP + 1} frames before segment {seg}")
        anchors[seg] = list(range(start - GROUP, start))
    if not anchors:
        raise ValueError(f"no reset in {len(lengths)} segments")
    if 1 + GROUP * len(anchors) > WINDOW:
        raise ValueError(f"{len(anchors)} resets do not fit into one {WINDOW}-frame window")
    return anchors


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work_dir", type=Path, required=True, help="work/ID of a finished run")
    ap.add_argument("--prompt_file", type=Path, required=True)
    ap.add_argument("--lora", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--reset", type=int, default=3, help="CONTEXT_RESET of the run")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--dry_run", action="store_true",
                    help="Only write conditioning_sheet.jpg and anchors.json")
    args = ap.parse_args()

    from PIL import Image, ImageDraw
    from regenhuman import config

    prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    if not prompt:
        ap.error(f"empty prompt: {args.prompt_file}")
    segments = sorted(args.work_dir.glob("s[0-9][0-9][0-9]"))
    overlays = [sorted((d / "overlay").glob("*.jpg")) for d in segments]
    if not segments or not all(overlays):
        ap.error(f"segments without overlay frames in {args.work_dir}")
    anchors = select_anchors([len(o) for o in overlays], args.reset)
    files = [f for o in overlays for f in o]
    indices = [0] + [i for group in anchors.values() for i in group]
    size = (config.WIDTH, config.HEIGHT)
    control = [Image.open(files[i]).convert("RGB").resize(size) for i in indices]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "anchors.json").write_text(json.dumps(
        {"work_dir": str(args.work_dir), "reset": args.reset, "prompt": prompt,
         "frames": indices, "anchors": anchors}, indent=2) + "\n")

    def sheet(frames, name):
        picks = [(0, "s000 start")] + [(GROUP * (k + 1), f"before s{seg:03d}")
                                       for k, seg in enumerate(anchors)]
        w, h = size[0] * 3 // 4, size[1] * 3 // 4
        out = Image.new("RGB", (3 * w, -(-len(picks) // 3) * h))
        for n, (i, label) in enumerate(picks):
            tile = frames[i].convert("RGB").resize((w, h))
            ImageDraw.Draw(tile).text((8, 8), label, fill=(255, 255, 0))
            out.paste(tile, (n % 3 * w, n // 3 * h))
        out.save(args.out_dir / name, quality=92)

    sheet(control, "conditioning_sheet.jpg")
    print(f"{len(anchors)} resets, {len(control)} frames in one window: {indices}")
    if args.dry_run:
        return

    from regenhuman import generate

    video = generate.generate_video(
        control, control[0], prompt, args.lora, args.out_dir / "anchors.mp4", fps=4,
        num_inference_steps=args.steps or config.NUM_INFERENCE_STEPS,
        seed=config.SEED if args.seed is None else args.seed)
    (args.out_dir / "frames").mkdir(exist_ok=True)
    for i, frame in zip(indices, video, strict=True):
        frame.save(args.out_dir / "frames" / f"{i:06d}.png")
    sheet(video, "sheet.jpg")
    print(f"Wrote {args.out_dir / 'sheet.jpg'}")


if __name__ == "__main__":
    main()
