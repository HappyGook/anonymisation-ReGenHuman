"""Carry-over between consecutive segments of a split video.

Chaining generations (each segment continues from the last generated frames
of the one before) lets errors compound: whatever is off in a segment's output
is fed to the next one as known ground truth, and the next pass amplifies it.
Measured on StructHuman batches, saturation inside the hallucinated human
regions climbs from ~1x the source to 1.5-2.2x within a few segments while the
background (rebuilt from real pixels every segment) stays put. This module
holds the counter-measures:

* lossless tail — a segment's last frames (and their human masks) are written
  as PNG next to its output, so the next segment does not read them back from
  a lossy H.264 file (``save_tail`` / ``load_tail``);
* colour anchor — the LAB mean/std of the human regions of the first segment
  are stored and every later segment's human regions are pulled back to them,
  so saturation/contrast drift cannot ratchet up (``color_stats`` /
  ``match_colors``);
* context softening — the carried-over frames are slightly low-passed inside
  the human regions before they are handed to the model: continuity needs
  colour, layout and identity, not pixel-level detail, and this keeps
  high-frequency artefacts from being copied forward (``soften``);
* source background (optional) — outside the enlarged human masks the
  carried-over frames get the real pixels back (``restore_background``).

Everything a segment carries forward lives in ``tail_dir(output_path)``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import numpy as np

ANCHOR_FILE = "color_anchor.json"
# Per-channel limits of the colour correction (OpenCV float LAB: L in [0, 100],
# a/b roughly [-127, 127]): it fixes drift, it must not repaint a segment whose
# people legitimately look different (someone in a red coat walks in).
MAX_SCALE = 1.5          # std ratio clamped to [1/MAX_SCALE, MAX_SCALE]
MAX_SHIFT = (10.0, 8.0, 8.0)   # |mean shift| per L, a, b channel


def tail_dir(output_path: Path) -> Path:
    """Directory holding what a segment carries into the next one."""
    output_path = Path(output_path)
    return output_path.parent / f"{output_path.stem}_tail"


def _to_np(frame) -> np.ndarray:
    return np.asarray(frame.convert("RGB") if hasattr(frame, "convert") else frame, dtype=np.uint8)


def load_masks(mask_dir: Path, n: int, size) -> List[np.ndarray]:
    """First ``n`` human masks of ``mask_dir`` (sorted), binary uint8 at ``size`` (W, H)."""
    files = sorted(Path(mask_dir).glob("*.png"))[:n]
    out = []
    for f in files:
        m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise RuntimeError(f"Cannot read mask {f}")
        m = cv2.resize(m, tuple(size), interpolation=cv2.INTER_NEAREST)
        out.append(np.where(m > 127, 255, 0).astype(np.uint8))
    return out


def _weight(mask: np.ndarray, grow: int = 7, feather: int = 7) -> np.ndarray:
    """Soft float weight in [0, 1] from a binary mask: dilated, then feathered."""
    if grow > 0:
        mask = cv2.dilate(mask, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    w = mask.astype(np.float32) / 255.0
    if feather > 0:
        w = cv2.GaussianBlur(w, (0, 0), feather)
    return w[..., None]


# ------------------------------------------------------------------ tail I/O
def save_tail(frames: Sequence, masks: Optional[Sequence[np.ndarray]], out_dir: Path, n: int):
    """Write the last ``n`` frames (and masks, if given) losslessly as PNG."""
    out_dir = Path(out_dir)
    for old in list(out_dir.glob("frame_*.png")) + list(out_dir.glob("mask_*.png")):
        old.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = list(frames)[-n:]
    masks = list(masks)[-n:] if masks is not None else None
    for i, f in enumerate(frames):
        cv2.imwrite(str(out_dir / f"frame_{i:03d}.png"), cv2.cvtColor(_to_np(f), cv2.COLOR_RGB2BGR))
        if masks is not None:
            cv2.imwrite(str(out_dir / f"mask_{i:03d}.png"), masks[i])


def load_tail(context_video: Path, n: int, size):
    """Last ``n`` generated frames before this segment, as (PIL frames, masks).

    Reads the lossless PNG tail written next to ``context_video`` when it holds
    at least ``n`` frames; otherwise (older runs) decodes the video itself and
    returns ``masks=None``.
    """
    from PIL import Image

    d = tail_dir(context_video)
    files = sorted(d.glob("frame_*.png"))
    if len(files) >= n:
        files = files[-n:]
        frames = [Image.open(f).convert("RGB").resize(tuple(size)) for f in files]
        mask_files = [d / f.name.replace("frame_", "mask_") for f in files]
        masks = None
        if all(m.exists() for m in mask_files):
            masks = [
                np.where(cv2.resize(cv2.imread(str(m), cv2.IMREAD_GRAYSCALE), tuple(size),
                                    interpolation=cv2.INTER_NEAREST) > 127, 255, 0).astype(np.uint8)
                for m in mask_files
            ]
        return frames, masks, "png"

    from collections import deque

    cap = cv2.VideoCapture(str(context_video))
    tail = deque(maxlen=n)
    ok, frame = cap.read()
    while ok:
        tail.append(frame)
        ok, frame = cap.read()
    cap.release()
    if not tail:
        raise RuntimeError(f"No frames decoded from context video {context_video}")
    frames = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).resize(tuple(size)) for f in tail]
    return frames, None, "mp4"


# ------------------------------------------------------ source background
def restore_background(frames: Sequence, sources: Sequence, masks: Sequence[np.ndarray],
                       grow: int = 24, feather: int = 4) -> List:
    """Replace the background of generated ``frames`` by the ``sources`` pixels.

    Used for the carried-over tail only, so background errors are not passed on.
    ``grow`` is well above 3x ``feather``: the generated pixels keep full weight
    up to and beyond the mask edge, so no real person pixels blend in there.
    """
    from PIL import Image

    out = []
    for f, s, m in zip(frames, sources, masks, strict=True):
        w = _weight(m, grow, feather)
        a = _to_np(f).astype(np.float32) * w + _to_np(s).astype(np.float32) * (1 - w)
        out.append(Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8)))
    return out


# ------------------------------------------------------------ softening
def soften(frames: Sequence, masks: Sequence[np.ndarray], sigma: float) -> List:
    """Gaussian low-pass of ``frames`` inside the (feathered) human masks."""
    from PIL import Image

    if sigma <= 0:
        return list(frames)
    out = []
    for f, m in zip(frames, masks):
        a = _to_np(f).astype(np.float32)
        b = cv2.GaussianBlur(a, (0, 0), sigma)
        w = _weight(m)
        out.append(Image.fromarray(np.clip(a * (1 - w) + b * w, 0, 255).astype(np.uint8)))
    return out


# ------------------------------------------------------- colour anchoring
def _lab(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def color_stats(frames: Sequence, masks: Sequence[np.ndarray]) -> Optional[dict]:
    """LAB mean/std over the human pixels of a whole clip (None if no human pixels)."""
    px = []
    for f, m in zip(frames, masks):
        sel = m > 127
        if sel.any():
            px.append(_lab(_to_np(f))[sel])
    if not px:
        return None
    px = np.concatenate(px)
    if len(px) < 1000:
        return None
    return {"mean": px.mean(0).tolist(), "std": np.maximum(px.std(0), 1e-3).tolist(),
            "pixels": int(len(px))}


def match_colors(frames: Sequence, masks: Sequence[np.ndarray], anchor: dict,
                 strength: float = 1.0):
    """Pull the human regions of ``frames`` towards the ``anchor`` LAB statistics.

    One transform for the whole clip (no flicker inside a segment), clamped by
    MAX_SCALE / MAX_SHIFT, blended by ``strength`` and the feathered mask, so the
    background is left untouched. Returns (frames, info).
    """
    from PIL import Image

    cur = color_stats(frames, masks)
    if strength <= 0 or anchor is None or cur is None:
        return list(frames), None
    mu_c, sd_c = np.array(cur["mean"]), np.array(cur["std"])
    mu_a, sd_a = np.array(anchor["mean"]), np.array(anchor["std"])
    scale = np.clip(sd_a / sd_c, 1 / MAX_SCALE, MAX_SCALE)
    shift = np.clip(mu_a - mu_c, -np.array(MAX_SHIFT), np.array(MAX_SHIFT))
    out = []
    for f, m in zip(frames, masks):
        rgb = _to_np(f)
        lab = _lab(rgb)
        lab_t = (lab - mu_c) * scale + mu_c + shift
        rgb_t = cv2.cvtColor(lab_t.astype(np.float32), cv2.COLOR_LAB2RGB) * 255.0
        w = _weight(m) * strength
        res = rgb.astype(np.float32) * (1 - w) + rgb_t * w
        out.append(Image.fromarray(np.clip(res + 0.5, 0, 255).astype(np.uint8)))
    info = {"scale": scale.round(3).tolist(), "shift": shift.round(2).tolist()}
    return out, info


def read_anchor(context_video: Optional[Path]) -> Optional[dict]:
    if context_video is None:
        return None
    p = tail_dir(context_video) / ANCHOR_FILE
    return json.loads(p.read_text()) if p.exists() else None


def write_anchor(anchor: dict, output_path: Path):
    d = tail_dir(output_path)
    d.mkdir(parents=True, exist_ok=True)
    (d / ANCHOR_FILE).write_text(json.dumps(anchor, indent=2) + "\n")

