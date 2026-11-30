#!/usr/bin/env python3
"""Cut clips into non-overlapping segments of exactly num_frames * stride
source frames, so that each segment yields at most num_frames (49) frames
once ReGenHuman sub-samples it with the same stride.

Used in two places:

1. Training data (scripts/prepare_dataset.py). prepare_dataset.py takes only
   the FIRST --num_frames (49) frames of a video, sampled with
   stride = frames.auto_stride(fps). Every training segment must therefore be
   complete, so the incomplete tail is dropped (default).

   Find the stride first (from the ReGenHuman repo root):
       python -c "from regenhuman import frames; print(frames.auto_stride(25.0))"
   (use your clips' real fps instead of 25.0)

       python split_clips.py --in_dir my_clips/ --out_dir data/segments --stride 2

2. Segmented inference (scripts/run_batch.sh). A single video is split and
   the shorter tail is kept, so the segments cover the whole clip and can be
   concatenated back after anonymisation:

       python split_clips.py --input clip.mp4 --out_dir runs/b/segments \\
           --stride 3 --keep_tail --name 001_clip

Segments are written as <name>_s000.mp4, <name>_s001.mp4, ... where <name>
defaults to the source video's stem. Existing segments are not re-encoded.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import cv2


def count_frames(video: Path) -> int:
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def split_video(video: Path, out_dir: Path, seg_len: int, crf: int,
                keep_tail: bool, name: str) -> int:
    """Write the segments of one video; returns the number of new files."""
    n_frames = count_frames(video)
    if keep_tail:
        n_seg = (n_frames + seg_len - 1) // seg_len
    else:
        n_seg = n_frames // seg_len  # the incomplete tail is dropped
    print(f"{video.name}: {n_frames} frames -> {n_seg} segments of <= {seg_len} frames")
    written = 0
    for k in range(n_seg):
        out = out_dir / f"{name}_s{k:03d}.mp4"
        if out.exists():
            continue
        start = k * seg_len
        end = start + seg_len - 1
        cmd = [
            "ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(video),
            "-vf", f"select='between(n,{start},{end})',setpts=N/FRAME_RATE/TB",
            "-frames:v", str(seg_len), "-an",
            "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
            str(out),
        ]
        subprocess.run(cmd, check=True)
        # The container's frame count can be an over-estimate: drop a
        # trailing segment that ended up past the last real frame.
        if count_frames(out) == 0:
            out.unlink()
            print(f"  {out.name}: empty (frame count over-estimated), removed")
            continue
        written += 1
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--in_dir", type=Path, help="Split every *.mp4 in this dir")
    src.add_argument("--input", type=Path, help="Split this single video")
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--stride", required=True, type=int,
                    help="Frame stride ReGenHuman will sample the segments with")
    ap.add_argument("--num_frames", type=int, default=49,
                    help="Sampled frames per segment (segment = num_frames * stride source frames)")
    ap.add_argument("--keep_tail", action="store_true",
                    help="Also write the final, shorter segment (needed to rejoin the clip)")
    ap.add_argument("--name", default=None,
                    help="Output name prefix (only with --input; default: video stem)")
    ap.add_argument("--crf", type=int, default=12, help="x264 quality (lower = better)")
    args = ap.parse_args()

    if args.name and not args.input:
        ap.error("--name can only be used with --input")

    seg_len = args.stride * args.num_frames
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.input:
        if not args.input.is_file():
            sys.exit(f"Input video not found: {args.input}")
        videos = [args.input]
    else:
        videos = sorted(args.in_dir.glob("*.mp4"))
    if not videos:
        sys.exit(f"No MP4s in {args.in_dir}")

    total = 0
    for video in videos:
        total += split_video(video, args.out_dir, seg_len, args.crf,
                             args.keep_tail, args.name or video.stem)
    print(f"done: {total} new segments in {args.out_dir}")


if __name__ == "__main__":
    main()
