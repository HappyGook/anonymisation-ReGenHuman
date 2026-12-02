#!/usr/bin/env python3
"""Cut clips into non-overlapping segments of at most num_frames * stride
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

2. Segmented inference (scripts/run_batch.sh). A single video is split with
   --keep_tail, so the segments cover the whole clip and can be concatenated
   back after anonymisation. The frames are spread evenly over the segments
   (e.g. 1471 frames -> 31 segments of 47-48 frames instead of 30 x 49 + 1),
   so there is never a tiny tail segment:

       python split_clips.py --input clip.mp4 --out_dir runs/b/segments \\
           --stride 3 --keep_tail --name 001_clip

Segments are written as <name>_s000.mp4, <name>_s001.mp4, ... where <name>
defaults to the source video's stem. Existing segments are not re-encoded.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def count_frames(video: Path) -> int:
    """Real number of video frames, by counting packets with ffprobe
    (cv2's CAP_PROP_FRAME_COUNT is only an estimate from duration * fps)."""
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True)
    try:
        return int(res.stdout.strip().split(",")[0])
    except ValueError:
        return 0


def segment_bounds(n_frames: int, stride: int, num_frames: int,
                   keep_tail: bool) -> list[tuple[int, int]]:
    """(start, length) in source frames of every segment.

    Without keep_tail every segment is exactly num_frames * stride frames and
    the incomplete tail is dropped. With keep_tail the clip is covered
    completely and the sampled frames are spread evenly over the segments
    (lengths differ by at most one sampled frame), so no segment is a tiny
    tail of 1-2 frames that the captioner and Wan cannot handle.
    """
    seg_len = num_frames * stride
    if not keep_tail:
        return [(k * seg_len, seg_len) for k in range(n_frames // seg_len)]
    n_sampled = -(-n_frames // stride)                 # ceil
    n_seg = -(-n_sampled // num_frames)
    if n_seg == 0:
        return []
    base, extra = divmod(n_sampled, n_seg)
    bounds, start = [], 0
    for k in range(n_seg):
        length = (base + (1 if k < extra else 0)) * stride
        bounds.append((start, length))
        start += length
    return bounds


def split_video(video: Path, out_dir: Path, stride: int, num_frames: int,
                crf: int, keep_tail: bool, name: str) -> int:
    """Write the segments of one video; returns the number of new files."""
    n_frames = count_frames(video)
    bounds = segment_bounds(n_frames, stride, num_frames, keep_tail)
    lengths = sorted({length for _, length in bounds})
    print(f"{video.name}: {n_frames} frames -> {len(bounds)} segments of "
          f"{'/'.join(map(str, lengths)) or 0} frames")
    written = 0
    for k, (start, seg_len) in enumerate(bounds):
        out = out_dir / f"{name}_s{k:03d}.mp4"
        if out.exists() and count_frames(out) > 0:
            continue
        end = start + seg_len - 1
        cmd = [
            "ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(video),
            "-vf", f"select='between(n,{start},{end})',setpts=N/FRAME_RATE/TB",
            "-frames:v", str(seg_len), "-an",
            "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
            str(out),
        ]
        subprocess.run(cmd, check=True)
        # Safety net: never keep a segment without frames.
        if count_frames(out) <= 0:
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
        total += split_video(video, args.out_dir, args.stride, args.num_frames,
                             args.crf, args.keep_tail, args.name or video.stem)
    print(f"done: {total} new segments in {args.out_dir}")


if __name__ == "__main__":
    main()
