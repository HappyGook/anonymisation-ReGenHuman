#!/usr/bin/env python3
"""
Generate video-generation prompts from whole videos with a local
Qwen3-VL model, loaded in-process via transformers (no server, no API).

The model is loaded ONCE and used for every video in the manifest.

Usage:
    python scripts/generate_prompt.py \
        --manifest runs/batch_01/manifest.txt \
        --output-dir runs/batch_01/prompts \
        --style-reference assets/examples/sample_caption.txt

Output files are named <NNN>_<video-stem>.txt (NNN = 1-based line number in
the manifest). With --name-by-stem they are named <video-stem>.txt instead;
scripts/run_batch.sh uses this for its per-segment manifest, whose segment
files are already named <NNN>_<video-stem>_s<KKK>.mp4.

--general-videos VIDEOS (run_batch.sh PROMPT_MODE=shared) keeps the segment
prompts of a video consistent. VIDEOS lists the full source videos; each first
gets one general prompt (<NNN>_<video-stem>_general.txt). A segment prompt is that
text word for word plus one or two sentences on the action in its own clip. These
prompts leave out clothing and identity details.
"""

import argparse
import re
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"

SYSTEM_PROMPT = """You write detailed prompts for synthetic video generation.

You are given a video. Describe the whole video as one continuous scene,
including how it evolves over time.

Write a single coherent prompt of approximately 120-180 words covering:
- Environment, setting, and background.
- Visible people, their approximate number, clothing, and positions.
- What the people do over time: movements, interactions, entering or
  leaving, changes of posture.
- Objects, furniture, and other scene elements.
- Camera viewpoint, framing, camera motion, lighting, and visual appearance.

Be concrete and visually descriptive. Do not speculate about anything that
cannot be established from the video. Write in present tense, as a direct
visual scene prompt.

Return only the prompt text. No title, commentary, markdown, or explanation."""


PRIVACY_RULES = """The video will be anonymised: every person is replaced by a new one. So never
describe clothing, accessories, hair, beards, glasses, age, or any other detail
of a person's appearance. Refer to people only by position and posture, for
example "the person seated at the front left"."""

GENERAL_PROMPT = f"""You write prompts for synthetic video generation.

You are given a full video. Write one general description of it that holds for
the whole duration, in approximately 90-130 words, covering:
- Environment, setting, background, main objects and furniture.
- The people who are present most of the time: how many there are in total,
  including those in the background, and where each main person sits or stands.
  Mention each person once.
- Camera viewpoint, framing, camera motion, lighting, and visual appearance.
Leave out events that happen only briefly.

{PRIVACY_RULES}

Mention only what is clearly visible. Write in present tense. Return only the
description. No title, commentary, markdown, or explanation."""

ACTION_PROMPT = f"""You write prompts for synthetic video generation.

You are given one short clip of a longer video and the GENERAL DESCRIPTION of the
whole video. Your text is appended to the GENERAL DESCRIPTION. Write one or two
short sentences, at most 45 words, on what the people do in this clip: visible
movements, posture changes, entering or leaving. If hardly anyone moves, say that
the people stay in place. Do not repeat the general description.

{PRIVACY_RULES}

Mention only what is clearly visible in the clip. Write in present tense. Return
only the sentences."""

GARMENTS = re.compile(
    r"\b(jackets?|coats?|hoodies?|sweaters?|shirts?|scar(?:f|ves)|hats?|caps?|beanies?|"
    r"jeans|trousers|dress(?:es)?|glasses|beards?|bearded|bald|hair(?:ed)?)\b", re.IGNORECASE)


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def probe_duration(video: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out)


def shrink_video(video: Path, dst: Path, max_fps: float, max_frames: int,
                 short_side: int) -> None:
    """Re-encode to a small clip covering the WHOLE video with a capped
    frame count, so that every frame in the file is used by the model."""
    duration = probe_duration(video)
    fps = max(min(max_fps, max_frames / max(duration, 0.1)), 0.25)
    # A clip shorter than a few output frames would come out of the fps
    # filter with 0 frames, which torchcodec cannot open ("Could not seek
    # file to pts=0"): keep all its source frames instead.
    if duration * fps < 4:
        log(f"  duration {duration:.2f}s: short clip, keeping all frames")
        fps_filter = ""
    else:
        log(f"  duration {duration:.1f}s -> {fps:.2f} fps (~{int(duration * fps)} frames)")
        fps_filter = f"fps={fps:.4f},"

    vf = (f"{fps_filter}"
          f"scale='if(gt(iw,ih),-2,{short_side})':'if(gt(iw,ih),{short_side},-2)'")
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-i", str(video), "-an", "-vf", vf,
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
         "-pix_fmt", "yuv420p", str(dst)],
        check=True,
    )


def build_messages(video_path: Path, style_reference: str) -> list[dict]:
    user_text = (
        "Describe this video as a detailed video-generation prompt. "
        "Cover the whole duration and mention how the people and the scene "
        "change over time. Do not invent unobservable details."
    )
    if style_reference:
        user_text += (
            "\n\nUse the following existing prompt as a STYLE REFERENCE for "
            "the level of detail and writing style. Do not copy its scene "
            f"content:\n\n{style_reference}"
        )
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "video", "video": str(video_path)},
            {"type": "text", "text": user_text},
        ]},
    ]


def general_messages(video_path: Path) -> list[dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": GENERAL_PROMPT}]},
        {"role": "user", "content": [
            {"type": "video", "video": str(video_path)},
            {"type": "text", "text": "Write the general description of this video."},
        ]},
    ]


def action_messages(video_path: Path, general: str) -> list[dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": ACTION_PROMPT}]},
        {"role": "user", "content": [
            {"type": "video", "video": str(video_path)},
            {"type": "text", "text": f"GENERAL DESCRIPTION:\n{general}\n\n"
                                     "Write the one or two sentences for this clip."},
        ]},
    ]


def join_prompt(general: str, action: str) -> str:
    """General prompt verbatim + at most two sentences of ``action``."""
    sentences = re.split(r"(?<=[.!?])\s+", action.strip())
    return f"{general} {' '.join(sentences[:2])}"


def video_id(segment: Path) -> str:
    """<NNN>_<video-stem> of a segment file <NNN>_<video-stem>_s<KKK>.mp4."""
    return re.sub(r"_s\d+$", "", segment.stem)


def read_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


def run_shared(segments: list[Path], videos: list[Path], out_dir: Path,
               skip_existing: bool, describe) -> int:
    """General prompt per video, then general + action per segment; returns failures.

    ``describe(video, make_messages)`` runs the model on one video file. Without a
    general prompt the segments of that video are skipped and count as failed.
    """
    sources = {f"{i:03d}_{v.stem}": v for i, v in enumerate(videos, start=1)}
    failed = 0

    def make(name: str, video: Path, make_messages, general: str = "") -> str:
        nonlocal failed
        out_file = out_dir / f"{name}.txt"
        if skip_existing and read_prompt(out_file):
            log(f"[{name}] exists, skipped")
            return read_prompt(out_file)
        log(f"[{name}] {video}")
        try:
            text = describe(video, make_messages)
            if general:
                text = join_prompt(general, text)
        except Exception:
            failed += 1
            out_file.unlink(missing_ok=True)
            log(f"[{name}] FAILED")
            traceback.print_exc()
            return ""
        out_file.write_text(text + "\n", encoding="utf-8")
        found = sorted({m.lower() for m in GARMENTS.findall(text)})
        if found:
            log(f"[{name}] WARNING: possible appearance details: {', '.join(found)}")
        log(f"[{name}] OK")
        return text

    current, general = None, ""
    for seg in segments:
        vid = video_id(seg)
        if vid != current:
            current = vid
            if vid not in sources:
                raise ValueError(f"segment {seg.name} matches no video of --general-videos")
            general = make(f"{vid}_general", sources[vid], general_messages)
        if not general:
            failed += 1
            log(f"[{seg.stem}] FAILED: no general prompt")
            continue
        make(seg.stem, seg, lambda p, g=general: action_messages(p, g), general)
    return failed


def describe_video(model, processor, messages: list[dict], max_new_tokens: int) -> str:
    import torch

    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    log(f"  input tokens: {inputs['input_ids'].shape[-1]}")

    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                   do_sample=False)
    trimmed = [out[len(inp):] for inp, out in zip(inputs["input_ids"], generated)]
    text = processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False, backend="torchcodec"
    )[0]

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"^\s*```(?:text)?\s*", "", text)
    text = re.sub(r"\s*```\s*$", "", text)
    text = " ".join(text.split())
    if not text:
        raise RuntimeError("model returned an empty response")
    return text


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, required=True,
                   help="Text file with one video path per line.")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--style-reference", type=Path, default=None)
    p.add_argument("--max-fps", type=float, default=2.0)
    p.add_argument("--max-frames", type=int, default=64)
    p.add_argument("--short-side", type=int, default=360)
    p.add_argument("--max-new-tokens", type=int, default=400)
    p.add_argument("--name-by-stem", action="store_true",
                   help="Name outputs <video-stem>.txt instead of <NNN>_<video-stem>.txt "
                        "(stems in the manifest must be unique).")
    p.add_argument("--skip-existing", action="store_true",
                   help="Keep prompts whose output file already exists and is non-empty.")
    p.add_argument("--general-videos", type=Path, default=None, metavar="VIDEOS",
                   help="Text file with the full source videos: write a general prompt per "
                        "video and build the segment prompts of --manifest on it (see above).")
    args = p.parse_args()
    if args.general_videos is not None and not args.name_by_stem:
        p.error("--general-videos needs --name-by-stem")

    style_reference = ""
    if args.style_reference is not None:
        if not args.style_reference.is_file():
            p.error(f"Style reference not found: {args.style_reference}")
        style_reference = args.style_reference.read_text(encoding="utf-8").strip()

    videos = [Path(line.strip()) for line in
              args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def out_file_for(index: int, video: Path) -> Path:
        vid_id = video.stem if args.name_by_stem else f"{index:03d}_{video.stem}"
        return args.output_dir / f"{vid_id}.txt"

    # Don't spend minutes loading the model when every prompt already exists
    if args.skip_existing:
        missing = [v for i, v in enumerate(videos, start=1)
                   if not (out_file_for(i, v).is_file() and out_file_for(i, v).stat().st_size > 0)]
        if not missing:
            log(f"All {len(videos)} prompts exist, nothing to generate")
            return
        log(f"{len(videos) - len(missing)} prompts exist, generating {len(missing)}")

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    log(f"Loading {MODEL_ID} ...")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype="auto", device_map={"": 0})
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    def describe(video: Path, make_messages) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            small = Path(tmp) / "small.mp4"
            shrink_video(video, small, args.max_fps, args.max_frames, args.short_side)
            return describe_video(model, processor, make_messages(small),
                                  args.max_new_tokens)

    if args.general_videos is not None:
        sources = [Path(line.strip()) for line in
                   args.general_videos.read_text(encoding="utf-8").splitlines() if line.strip()]
        failed = run_shared(videos, sources, args.output_dir, args.skip_existing, describe)
        log(f"Done: {failed} failed")
        sys.exit(1 if failed else 0)

    failed = 0
    for index, video in enumerate(videos, start=1):
        vid_id = video.stem if args.name_by_stem else f"{index:03d}_{video.stem}"
        out_file = args.output_dir / f"{vid_id}.txt"
        if args.skip_existing and out_file.is_file() and out_file.stat().st_size > 0:
            log(f"[{vid_id}] exists, skipped")
            continue
        log(f"[{vid_id}] {video}")
        try:
            prompt = describe(video, lambda p: build_messages(p, style_reference))
            out_file.write_text(prompt + "\n", encoding="utf-8")
            log(f"[{vid_id}] OK")
        except Exception:
            failed += 1
            out_file.unlink(missing_ok=True)
            log(f"[{vid_id}] FAILED")
            traceback.print_exc()

    log(f"Done: {len(videos) - failed} ok, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()