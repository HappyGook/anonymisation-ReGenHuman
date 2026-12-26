#!/usr/bin/env python3
"""Experiment F: turn the frames of anchor_pass.py into tails demo.py can read.

For the start of the video and every chain reset sKKK this writes
OUT/sKKK/output_tail/ with 5 frames, their masks and a colour reference, so that
  * the first segment of a group uses   --context_video OUT/sKKK/output.mp4
  * the last segment of the group before uses --end_context OUT/sKKK/output.mp4
(output.mp4 itself does not exist; only the tail next to it is read.)

The window has 4 frames per reset. The oldest is repeated to fill the 5 context
frames; for s000 frame 0 is repeated. The background gets its real pixels back.
The colour reference of a group is the mean over its start and end anchors.

    python scripts/prepare_anchor_tails.py --anchors_dir runs/exp_E/anchors \\
        --work_dir runs/exp_D/work/ID --out_dir runs/exp_F/tails
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from regenhuman import carryover, config  # noqa: E402


def mean_stats(stats: list) -> dict | None:
    """Mean colour statistics of the anchors that show people (None: none does)."""
    stats = [s for s in stats if s is not None]
    if not stats:
        return None
    return {"mean": np.mean([s["mean"] for s in stats], 0).tolist(),
            "std": np.mean([s["std"] for s in stats], 0).tolist(),
            "pixels": sum(s["pixels"] for s in stats)}


def main():
    import cv2
    from PIL import Image

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anchors_dir", type=Path, required=True)
    ap.add_argument("--work_dir", type=Path, required=True,
                    help="work/ID whose frames/ and masks/ belong to the anchors")
    ap.add_argument("--out_dir", type=Path, required=True)
    args = ap.parse_args()

    info = json.loads((args.anchors_dir / "anchors.json").read_text())
    segments = sorted(args.work_dir.glob("s[0-9][0-9][0-9]"))
    sources = [f for d in segments for f in sorted((d / "frames").glob("*.jpg"))]
    masks = [f for d in segments for f in sorted((d / "masks").glob("*.png"))]
    overlays = [f for d in segments for f in sorted((d / "overlay").glob("*.jpg"))]
    if not len(sources) == len(masks) == len(overlays):
        ap.error(f"{len(sources)} frames, {len(masks)} masks, {len(overlays)} overlays in {args.work_dir}")
    size = (config.WIDTH, config.HEIGHT)

    groups = {0: [0] * 5}
    for seg, idx in sorted(info["anchors"].items(), key=lambda kv: int(kv[0])):
        groups[int(seg)] = [idx[0], *idx]

    loaded, stats = {}, {}
    for seg, idx in groups.items():
        frames = [Image.open(args.anchors_dir / "frames" / f"{i:06d}.png").convert("RGB") for i in idx]
        m = [np.where(cv2.resize(cv2.imread(str(masks[i]), cv2.IMREAD_GRAYSCALE), size,
                                 interpolation=cv2.INTER_NEAREST) > 127, 255, 0).astype(np.uint8)
             for i in idx]
        src = [Image.open(sources[i]).convert("RGB").resize(size) for i in idx]
        loaded[seg] = (carryover.restore_background(frames, src, m), m)
        stats[seg] = carryover.color_stats(frames, m)

    order = list(groups)
    for n, seg in enumerate(order):
        output = args.out_dir / f"s{seg:03d}" / "output.mp4"
        carryover.save_tail(*loaded[seg], carryover.tail_dir(output), 5)
        reference = mean_stats([stats[s] for s in order[n:n + 2]])
        if reference is not None:
            carryover.write_anchor(reference, output)
        print(f"s{seg:03d}: frames {groups[seg]}, colour "
              f"{np.round(reference['mean'], 1).tolist() if reference else None}")


if __name__ == "__main__":
    main()
