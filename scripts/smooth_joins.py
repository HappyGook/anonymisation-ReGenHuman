#!/usr/bin/env python3
"""Join the segments of an experiment F run and soften the visible joins (CPU only).

The picture snaps in two places: at the first frame of a segment, and where the
known end frames (demo.py --end_context) begin. Around each, the frame on the other
side is moved along the motion of the SOURCE video and mixed in with falling weight
over --window frames. Where that motion is unreliable (people crossing, fast
movement) the generated frame is kept. Mixed frames are slightly softer.

    python scripts/smooth_joins.py --work_dir runs/exp_F/work/ID --out joined.mp4
"""

import argparse
import json
import os
import subprocess
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np


def known_end(n_frames: int, params: dict) -> int:
    """Known frames at the end of a segment (see chunked.generate): the last latent."""
    if not params.get("end_context"):
        return 0
    return 4 - (1 - params["context_frames"] - n_frames) % 4


def plan(lengths: list[int], ends: list[int], window: int) -> list[tuple[int, int, float]]:
    """(frame, reference frame, weight of the reference) for every frame to mix."""
    jobs, start = [], 0
    for n, end in zip(lengths, ends, strict=True):
        fade_in = min(window, (n - end) // 2) if start else 0
        fade_out = min(window, n - end - fade_in) if end else 0
        jobs += [(start + i, start - 1, 1 - (i + 1) / (fade_in + 1)) for i in range(fade_in)]
        first = start + n - end
        jobs += [(first - 1 - i, first, 1 - (i + 1) / (fade_out + 1)) for i in range(fade_out)]
        start += n
    return [j for j in jobs if j[2] > 0]


def mix(frame, ref, src_frame, src_ref, weight: float) -> np.ndarray:
    """``frame`` mixed with ``ref`` moved along the source motion between the two."""
    h, w = frame.shape[:2]
    gray = [cv2.cvtColor(s, cv2.COLOR_BGR2GRAY) for s in (src_frame, src_ref)]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    there, back = dis.calc(gray[0], gray[1], None), dis.calc(gray[1], gray[0], None)
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    def move(img):
        return cv2.remap(img, x + there[..., 0], y + there[..., 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    round_trip = np.linalg.norm(there + move(back), axis=2)
    colour = np.abs(move(src_ref).astype(np.float32) - src_frame).mean(2)
    ok = ((round_trip < 1.5) & (cv2.GaussianBlur(colour, (0, 0), 2) < 14)).astype(np.float32)
    ok = cv2.GaussianBlur(ok, (0, 0), 3)[..., None]
    a = frame.astype(np.float32)
    return np.clip(a + (move(ref).astype(np.float32) - a) * weight * ok + 0.5, 0, 255).astype(np.uint8)


def _job(args):
    cv2.setNumThreads(1)
    frame, ref, src_frame, src_ref, weight = args
    size = (frame.shape[1], frame.shape[0])
    return mix(frame, ref, *(cv2.resize(cv2.imread(str(p)), size) for p in (src_frame, src_ref)), weight)


def read_video(path: Path) -> list[np.ndarray]:
    cap, frames = cv2.VideoCapture(str(path)), []
    ok, frame = cap.read()
    while ok:
        frames.append(frame)
        ok, frame = cap.read()
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames in {path}")
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work_dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--segments", type=int, default=0, help="only the first N segments (0 = all)")
    ap.add_argument("--window", type=int, default=12, help="frames to spread a join over")
    args = ap.parse_args()

    dirs = sorted(args.work_dir.glob("s[0-9][0-9][0-9]"))
    dirs = dirs[:args.segments] if args.segments else dirs
    if not dirs:
        ap.error(f"no segments in {args.work_dir}")
    frames, sources, lengths, ends = [], [], [], []
    for d in dirs:
        params = json.loads((d / "meta.json").read_text())["params"]
        clip, src = read_video(d / "output.mp4"), sorted((d / "frames").glob("*.jpg"))
        if len(clip) != len(src):
            raise RuntimeError(f"{d}: {len(clip)} generated but {len(src)} source frames")
        frames += clip
        sources += src
        lengths.append(len(clip))
        ends.append(known_end(len(clip), params))

    jobs = plan(lengths, ends, args.window)
    work = ((frames[j], frames[r], sources[j], sources[r], w) for j, r, w in jobs)
    with Pool(max(1, min(8, (os.cpu_count() or 2) - 1))) as pool:
        # the references are never mixed themselves, so writing back in place is safe
        for (j, _, _), img in zip(jobs, pool.imap(_job, work, 2)):
            frames[j] = img

    h, w = frames[0].shape[:2]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{w}x{h}", "-r", str(params["fps_out"]), "-i", "-", "-c:v", "libx264",
         "-crf", "12", "-pix_fmt", "yuv420p", str(args.out)], stdin=subprocess.PIPE)
    for f in frames:
        enc.stdin.write(f.tobytes())
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("ffmpeg failed")
    print(f"{len(frames)} frames, {len(jobs)} mixed around {len(dirs) - 1} segment starts "
          f"and {sum(e > 0 for e in ends)} known ends: {args.out}")


if __name__ == "__main__":
    main()
