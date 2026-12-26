"""Wan2.1-VACE-1.3B generation with a ReGenHuman LoRA.

Loads the base model (auto-downloading into ``models/`` on first use — set
``DIFFSYNTH_DOWNLOAD_SOURCE=huggingface`` to pull from Hugging Face instead
of ModelScope, or pass ``wan_dir`` for a pre-downloaded copy), applies the
42 MB LoRA to the VACE context adapter, and generates the anonymized video
from the conditioning frames.
"""

import gc
import os
from pathlib import Path
from typing import Callable, List, Optional

from . import chunked, config

WAN_REPO = "Wan-AI/Wan2.1-VACE-14B"
TOKENIZER_REPO = "Wan-AI/Wan2.1-T2V-1.3B"
# DiffSynth redirects the T5 and VAE .pth files to safetensors copies here.
CONVERTED_REPO = "DiffSynth-Studio/Wan-Series-Converted-Safetensors"


def _skip_download() -> bool:
    return os.environ.get("DIFFSYNTH_SKIP_DOWNLOAD", "").lower() == "true"


def _find_local(root: Path, candidates, directory: bool = False):
    """Return the first local match of (repo, glob pattern) under ``root``.

    A pattern matching several files (sharded DiT) returns the sorted list.
    """
    for repo, pattern in candidates:
        if directory:
            path = root / repo / pattern
            if path.is_dir():
                return str(path)
            continue
        matches = sorted(str(p) for p in (root / repo).glob(pattern) if p.is_file())
        if matches:
            return matches[0] if len(matches) == 1 else matches
    tried = ", ".join(str(root / repo / pattern) for repo, pattern in candidates)
    raise FileNotFoundError(
        f"DIFFSYNTH_SKIP_DOWNLOAD=true but no local model file found (tried: {tried}). "
        "Run once with DIFFSYNTH_SKIP_DOWNLOAD=false to download the weights."
    )


def _install_vace_mask_fix(pipe):
    """Make VACE's temporal mask match the frames each latent encodes.

    DiffSynth (a6884f6) shrinks the per-frame VACE mask to latent resolution
    with ``interpolate(..., mode='nearest-exact')``, so latent ``j`` takes the
    mask of frame ~``4j + 1``, the first frame of the NEXT latent group (for 49
    frames: 1, 5, 9, ...), while the Wan VAE packs frame 0 into latent 0 and
    frames ``4j-3 .. 4j`` into latent ``j``. With frames carried over as known
    (mask 0), the last carried latent was therefore flagged "generate" with a
    flat gray control (StructHuman's "person here" signal): for 5 carried
    frames only frame 0 was actually treated as known.

    The replacement unit keeps DiffSynth's encoding and only rebuilds the mask
    channels: latent 0 takes frame 0, latent ``j`` the max over its four frames
    (a latent counts as known only if all its frames are). Without a mask
    (single segments, no carry-over) nothing changes.
    """
    import torch
    from einops import rearrange
    from diffsynth.pipelines.wan_video import WanVideoUnit_VACE

    class AlignedMaskVACE(WanVideoUnit_VACE):
        def process(self, pipe, **kw):
            out = super().process(pipe, **kw)
            mask = kw.get("vace_video_mask")
            ctx = out.get("vace_context")
            if mask is None or ctx is None:
                return out
            m = pipe.preprocess_video(mask, min_value=0, max_value=1)
            m = rearrange(m[0, 0], "T (H P) (W Q) -> 1 (P Q) T H W", P=8, Q=8)
            t = m.shape[2]
            groups = [m[:, :, :1]] + [
                m[:, :, 4 * j - 3:min(4 * j + 1, t)].amax(dim=2, keepdim=True)
                for j in range(1, (t + 3) // 4)
            ]
            m = torch.cat(groups, dim=2)
            n_lat, n_ch = m.shape[2], m.shape[1]
            # vace_context = [inactive | reactive | mask] on channels and
            # [reference latents | video latents] in time; the mask channels
            # of the reference latents stay zero.
            ctx[:, -n_ch:, -n_lat:] = m.to(dtype=ctx.dtype, device=ctx.device)
            return out

    replaced = 0
    for i, unit in enumerate(pipe.units):
        if type(unit) is WanVideoUnit_VACE:
            pipe.units[i] = AlignedMaskVACE()
            replaced += 1
    if replaced != 1:
        raise RuntimeError(f"expected one WanVideoUnit_VACE in the pipeline, found {replaced}")


def load_pipeline(lora_path: Path, wan_dir: Path = None):
    """Build the WanVideoPipeline and load the ReGenHuman LoRA."""
    import torch
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline

    if wan_dir is not None:
        base = Path(wan_dir)
        model_configs = [
            ModelConfig(path=str(base / "diffusion_pytorch_model.safetensors")),
            ModelConfig(path=str(base / "models_t5_umt5-xxl-enc-bf16.pth")),
            ModelConfig(path=str(base / "Wan2.1_VAE.pth")),
        ]
        tokenizer_config = ModelConfig(path=str(base / "google" / "umt5-xxl"))
    elif _skip_download():
        # DiffSynth (a6884f6) only resolves model_id/origin_file_pattern to a
        # file path inside its download step, so with DIFFSYNTH_SKIP_DOWNLOAD
        # set every ModelConfig keeps path=None and loading crashes. Resolve
        # the already-downloaded files from disk ourselves instead.
        root = Path(os.environ.get("DIFFSYNTH_MODEL_BASE_PATH") or config.WAN_MODELS_DIR)
        model_configs = [
            ModelConfig(path=_find_local(root, [(WAN_REPO, "diffusion_pytorch_model*.safetensors")])),
            ModelConfig(path=_find_local(root, [
                (CONVERTED_REPO, "models_t5_umt5-xxl-enc-bf16.safetensors"),
                (WAN_REPO, "models_t5_umt5-xxl-enc-bf16.pth"),
            ])),
            ModelConfig(path=_find_local(root, [
                (CONVERTED_REPO, "Wan2.1_VAE.safetensors"),
                (WAN_REPO, "Wan2.1_VAE.pth"),
            ])),
        ]
        tokenizer_config = ModelConfig(
            path=_find_local(root, [(TOKENIZER_REPO, "google/umt5-xxl")], directory=True),
        )
    else:
        root = str(config.WAN_MODELS_DIR)
        model_configs = [
            ModelConfig(model_id=WAN_REPO, origin_file_pattern="diffusion_pytorch_model*.safetensors", local_model_path=root),
            ModelConfig(model_id=WAN_REPO, origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth", local_model_path=root),
            ModelConfig(model_id=WAN_REPO, origin_file_pattern="Wan2.1_VAE.pth", local_model_path=root),
        ]
        tokenizer_config = ModelConfig(
            model_id=TOKENIZER_REPO, origin_file_pattern="google/umt5-xxl/", local_model_path=root,
        )

    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=model_configs,
        tokenizer_config=tokenizer_config,
    )

    lora_path = Path(lora_path)
    if not lora_path.exists():
        raise FileNotFoundError(f"LoRA checkpoint not found: {lora_path}")
    pipe.load_lora(pipe.vace, str(lora_path), alpha=config.LORA_ALPHA)
    _install_vace_mask_fix(pipe)
    return pipe


def generate_video(
    overlay_frames: List,          # PIL RGB frames at (WIDTH, HEIGHT)
    ref_img,                       # PIL RGB reference image (first overlay frame)
    prompt: str,
    lora_path: Path,
    output_path: Path,
    wan_dir: Path = None,
    num_inference_steps: int = config.NUM_INFERENCE_STEPS,
    cfg_scale: float = config.CFG_SCALE,
    seed: int = config.SEED,
    chunk_size: int = config.CHUNK_SIZE,
    frame_overlap: int = config.FRAME_OVERLAP,
    fps: float = config.OUTPUT_FPS,
    context_frames: List = None,
    end_frames: List = None,
    postprocess: Optional[Callable[[List], List]] = None,
) -> List:
    """Generate the anonymized video, save it to ``output_path`` and return its frames.

    ``context_frames``: generated frames preceding this clip, ``end_frames``:
    known versions of its last 4 frames (see chunked.generate).
    ``postprocess``: applied to the generated frames before they are saved.
    """
    import torch
    from diffsynth.utils.data import save_video

    pipe = load_pipeline(lora_path, wan_dir=wan_dir)

    video = chunked.generate(
        pipe=pipe,
        control_frames=overlay_frames,
        ref_img=ref_img,
        prompt=prompt,
        negative_prompt=config.NEGATIVE_PROMPT,
        seed=seed,
        chunk_size=chunk_size,
        frame_overlap=frame_overlap,
        num_inference_steps=num_inference_steps,
        cfg_scale=cfg_scale,
        context_frames=context_frames,
        end_frames=end_frames,
    )
    if len(video) > len(overlay_frames):
        video = video[: len(overlay_frames)]
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    if postprocess is not None:
        video = postprocess(list(video))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # quality 9 (DiffSynth's default): the joined batch output is built from
    # these files, so keep compression artefacts out of them.
    save_video(video, str(output_path), fps=fps, quality=9)
    return list(video)
