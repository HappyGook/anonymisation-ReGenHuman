"""Structural-conditioning compositing for the two ReGenHuman variants.

StructAll   : grayscale depth everywhere; inside the human mask the depth is
              soft-blended to the frame's mean depth value; DWPose skeleton
              strokes pasted on top.
StructHuman : original RGB frame; inside the human mask a constant gray
              (128,128,128) fill; DWPose skeleton strokes pasted on top.
"""

import cv2
import numpy as np


class MaskCoverageError(RuntimeError):
    """Raised when human masks are missing/empty and compositing would leak."""


def _paste_pose(base: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Paste DWPose strokes (any pixel with gray value > 10) onto ``base``."""
    gray = cv2.cvtColor(pose, cv2.COLOR_BGR2GRAY)
    _, pm = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    pm_inv = cv2.bitwise_not(pm)
    bg = cv2.bitwise_and(base, base, mask=pm_inv)
    fg = cv2.bitwise_and(pose, pose, mask=pm)
    return cv2.add(bg, fg)


def clip_pose(pose: np.ndarray, human_mask: np.ndarray, margin: int,
              min_inside: float = 0.2) -> np.ndarray:
    """Remove skeleton strokes more than ``margin`` px outside the human mask.

    DWPose extrapolates limbs behind furniture; those strokes land on real
    background and the model renders them as coloured sticks. A connected
    skeleton lying mostly outside the mask (< ``min_inside`` of its pixels
    inside) is kept whole: it may be a person the segmenter missed, and the
    strokes are then the only cue to redraw them.
    """
    h, w = pose.shape[:2]
    mask = cv2.resize(human_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    k = 2 * max(int(margin), 0) + 1
    near = cv2.dilate((mask > 127).astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    strokes = (cv2.cvtColor(pose, cv2.COLOR_BGR2GRAY) > 10).astype(np.uint8)
    n, labels = cv2.connectedComponents(strokes, connectivity=8)
    total = np.bincount(labels.ravel(), minlength=n)
    inside = np.bincount(labels[near], minlength=n)
    clip = inside >= min_inside * total
    clip[0] = True      # not a skeleton: JPEG noise around the strokes
    out = pose.copy()
    out[~near & clip[labels]] = 0
    return out


def _blend_fill(base: np.ndarray, mask: np.ndarray, fill: np.ndarray) -> np.ndarray:
    """Soft-blend ``fill`` into ``base`` where ``mask`` (uint8 0-255) is set."""
    mf = mask.astype(np.float32) / 255.0
    m3 = np.stack([mf] * 3, axis=-1)
    return (base.astype(np.float32) * (1 - m3) + fill.astype(np.float32) * m3).astype(np.uint8)


def compose_structall(depth: np.ndarray, pose: np.ndarray, human_mask: np.ndarray) -> np.ndarray:
    """StructAll conditioning frame (full-scene regeneration variant)."""
    h, w = depth.shape[:2]
    pose = cv2.resize(pose, (w, h))
    hm = cv2.resize(human_mask, (w, h))
    fill_val = int(np.mean(depth))
    fill = np.full_like(depth, (fill_val, fill_val, fill_val), dtype=np.uint8)
    out = _blend_fill(depth, hm, fill)
    return _paste_pose(out, pose)


def compose_structhuman(frame: np.ndarray, pose: np.ndarray, human_mask: np.ndarray) -> np.ndarray:
    """StructHuman conditioning frame (background-preserving variant)."""
    h, w = frame.shape[:2]
    pose = cv2.resize(pose, (w, h))
    hm = cv2.resize(human_mask, (w, h))
    fill = np.full_like(frame, (128, 128, 128), dtype=np.uint8)
    out = _blend_fill(frame, hm, fill)
    return _paste_pose(out, pose)


def pose_has_person(pose: np.ndarray, min_pixels: int = 50) -> bool:
    """True if a DWPose rendering (skeleton on black) shows any skeleton.

    Uses the same stroke threshold as ``_paste_pose``; ``min_pixels`` ignores
    JPEG noise on the black canvas.
    """
    gray = cv2.cvtColor(pose, cv2.COLOR_BGR2GRAY) if pose.ndim == 3 else pose
    return int((gray > 10).sum()) >= min_pixels


def check_mask_coverage(coverages, variant: str, min_coverage: float = 0.0,
                        no_person=None):
    """Validate per-frame human-mask coverage before compositing.

    ``coverages`` is a list of (frame_name, fraction-of-pixels-masked).
    For StructHuman an empty mask means the original person would be pasted
    into the output background verbatim — that is a privacy leak, so we
    hard-fail. For StructAll the person region is already abstracted to
    depth, so we only warn.

    ``no_person``: frame names in which an independent detector (DWPose) found
    no person either. An empty mask there is correct, not a segmenter miss.
    None = no second check was made.
    """
    checked = no_person is not None
    no_person = set(no_person or ())
    bad = [name for name, c in coverages if c <= min_coverage and name not in no_person]
    if not bad:
        return
    msg = (
        f"{len(bad)}/{len(coverages)} frames have no human mask "
        f"(e.g. {bad[:5]}). The segmenter found no person there"
        + (", but the pose detector did." if checked else ".")
    )
    if variant == "structhuman":
        raise MaskCoverageError(
            msg + " Refusing to composite StructHuman frames: the original "
            "person would appear unmasked in the conditioning video. "
            "Check the clip (is a person visible?) or try --segmenter "
            "grounded_sam2."
        )
    print(f"[warn] {msg} StructAll will show unmasked depth in those frames.")
