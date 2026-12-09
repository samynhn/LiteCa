# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Shared staged inference for the standalone LiteCa runners."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from liteca import LiteCaConfig, apply_patch, load_model_config

if TYPE_CHECKING:
    from diffusers import DiffusionPipeline


WAN_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)


# CogVideoX text_encoder fail-fast (2026-12-08): the text_encoder weights
# downloaded on 2026-12-07 had the exact expected byte sizes yet 79/219
# tensors were all zeros, so every CogVideoX run silently became an
# unconditional generation -- only caught afterwards from identical video
# MD5s. Probe the loaded encoder with one short sentence right after load;
# a (near-)zero T5 output means the weights are corrupt. One extra T5
# forward is negligible next to a full video run.
TEXT_ENCODER_PROBE_PROMPT = "Ocean waves at sunset."
TEXT_ENCODER_PROBE_MAX_ABS = 1e-6


def check_text_encoder_output(embeds: Tensor) -> None:
    """Raise if a text-encoder output is all (or nearly all) zeros.

    Pure-tensor check, so it can be unit-tested without loading any model.
    """
    if embeds is None or embeds.numel() == 0:
        raise RuntimeError(
            "CogVideoX text_encoder returned an empty output for the probe "
            "prompt -- the text_encoder weights are most likely corrupt. "
            "Re-download the two text_encoder files and run "
            "check-zero-tensors.py on the text_encoder directory before "
            "running again."
        )
    max_abs = embeds.detach().float().abs().max().item()
    if not math.isfinite(max_abs) or max_abs < TEXT_ENCODER_PROBE_MAX_ABS:
        raise RuntimeError(
            "CogVideoX text_encoder output is all (or nearly all) zeros "
            f"(max |.| = {max_abs:.3g}) for the probe prompt "
            f"{TEXT_ENCODER_PROBE_PROMPT!r} -- the text_encoder weights are "
            "most likely corrupt. Re-download the two text_encoder files "
            "and run check-zero-tensors.py on the text_encoder directory "
            "before running again."
        )


@torch.inference_mode()
def check_cogvideox_text_encoder(
    pipe: DiffusionPipeline, settings: Settings
) -> None:
    """Encode one short probe prompt and fail fast if the output is all zeros."""
    embeds, _ = pipe.encode_prompt(
        prompt=TEXT_ENCODER_PROBE_PROMPT,
        device=torch.device(settings.device),
        max_sequence_length=226,
        do_classifier_free_guidance=False,
    )
    check_text_encoder_output(embeds)


@dataclass(frozen=True)
class ModelPreset:
    model_id: str
    pipeline: str
    width: int
    height: int
    guidance: float
    frames: int | None = None
    fps: int | None = None
    true_cfg: float = 1.0
    negative_prompt: str | None = None
    encoder_dtype: str = "bfloat16"
    transformer_dtype: str = "bfloat16"
    vae_dtype: str = "bfloat16"
    seed_on_cpu: bool = False
    second_encoder: bool = False


MODELS = {
    "flux": ModelPreset(
        "black-forest-labs/FLUX.1-dev",
        "FluxPipeline",
        1024,
        1024,
        3.5,
        second_encoder=True,
    ),
    "qwen_image": ModelPreset(
        "Qwen/Qwen-Image-2512",
        "QwenImagePipeline",
        1024,
        1024,
        1.0,
        true_cfg=2.5,
        negative_prompt=" ",
        seed_on_cpu=True,
    ),
    "wan": ModelPreset(
        "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "WanPipeline",
        832,
        480,
        5.0,
        frames=81,
        fps=16,
        negative_prompt=WAN_NEGATIVE_PROMPT,
        transformer_dtype="float32",
        vae_dtype="float32",
    ),
    "hunyuan_video": ModelPreset(
        "hunyuanvideo-community/HunyuanVideo",
        "HunyuanVideoPipeline",
        640,
        480,
        6.0,
        frames=65,
        fps=24,
        encoder_dtype="float16",
        vae_dtype="float16",
        second_encoder=True,
    ),
    "cogvideox": ModelPreset(
        "THUDM/CogVideoX-2b",
        "CogVideoXPipeline",
        720,
        480,
        6.0,
        frames=49,
        fps=8,
        negative_prompt="",
        encoder_dtype="float16",
        transformer_dtype="float16",
        vae_dtype="float16",
    ),
}

Embeddings = dict[str, Tensor | None]


@dataclass(frozen=True)
class Settings:
    model: str
    model_id: str
    device: str
    width: int
    height: int
    frames: int | None
    steps: int
    seed: int
    dtype: str | None
    cpu_offload: bool
    local_files_only: bool
    liteca: LiteCaConfig | None
    formal_precision: bool = False

    @property
    def checkpoint_precision(self) -> bool:
        return self.dtype is None and not self.formal_precision

    @property
    def preset(self) -> ModelPreset:
        return MODELS[self.model]

    @property
    def extension(self) -> str:
        return ".mp4" if self.frames is not None else ".png"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--model-id", help="Diffusers checkpoint ID or local directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--frames", type=int, help="Video length in frames")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20010129)  # My birthday :)
    parser.add_argument(
        "--cpu-offload",
        action="store_true",
        help="Move the stage's weights back to CPU after GPU execution",
    )
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument(
        "--formal-precision",
        action="store_true",
        help="Use the dtype settings from the formal experiments",
    )
    precision.add_argument(
        "--dtype",
        choices=("float32", "float16", "bfloat16"),
        help="Override all stage dtypes (default: read each component checkpoint)",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--no-liteca", action="store_true", help="Uncached baseline")


def settings_from_args(args: argparse.Namespace) -> Settings:
    preset = MODELS[args.model]
    device = torch.device(args.device)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("--device must be a CUDA or CPU device")
    if args.cpu_offload and device.type != "cuda":
        raise ValueError("--cpu-offload requires CUDA execution")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    width = preset.width if args.width is None else args.width
    height = preset.height if args.height is None else args.height
    if any(value < 16 or value % 16 for value in (width, height)):
        raise ValueError("width and height must be positive multiples of 16")
    frames = preset.frames if args.frames is None else args.frames
    if args.frames is not None and preset.frames is None:
        raise ValueError("--frames is available for video models")
    if frames is not None and (frames < 1 or (frames - 1) % 4):
        raise ValueError("the number of frames must be 4n + 1")
    if args.steps < 1:
        raise ValueError("--steps must be positive")
    if not 0 <= args.seed < 2**64:
        raise ValueError("--seed must be an unsigned 64-bit integer")

    liteca = None if args.no_liteca else load_model_config(args.model)
    if liteca is not None and args.dtype is None and not args.formal_precision:
        liteca = replace(liteca, cache_precision="model")

    return Settings(
        model=args.model,
        model_id=args.model_id or preset.model_id,
        device=str(device),
        width=width,
        height=height,
        frames=frames,
        steps=args.steps,
        seed=args.seed,
        dtype=args.dtype,
        cpu_offload=args.cpu_offload,
        local_files_only=args.local_files_only,
        liteca=liteca,
        formal_precision=args.formal_precision,
    )


def _weight_files(folder: Path, filename: str) -> tuple[Path, ...]:
    weights = folder / filename
    if weights.is_file():
        return (weights,)
    index = folder / f"{filename}.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        return tuple(folder / name for name in sorted(set(weight_map.values())))
    return ()


def _checkpoint_dtype(folder: Path, library: str) -> torch.dtype:
    from safetensors import safe_open

    stem = "diffusion_pytorch_model" if library == "diffusers" else "model"
    float_dtypes = {
        "F64": torch.float64,
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
    }
    dtypes = set()
    files = _weight_files(folder, f"{stem}.safetensors")
    for weights in files:
        with safe_open(weights, framework="pt") as checkpoint:
            for key in checkpoint.keys():
                dtype = checkpoint.get_slice(key).get_dtype()
                if dtype in float_dtypes:
                    dtypes.add(float_dtypes[dtype])
    if not files:
        stem = stem if library == "diffusers" else "pytorch_model"
        for weights in _weight_files(folder, f"{stem}.bin"):
            state = torch.load(weights, map_location="meta", weights_only=True)
            dtypes.update(
                value.dtype for value in state.values() if value.is_floating_point()
            )
            del state
    if len(dtypes) != 1:
        found = ", ".join(sorted(map(str, dtypes))) or "none"
        raise ValueError(
            f"expected one floating weight dtype in {folder} (found {found}). "
            "Select --dtype or --formal-precision to load with an explicit dtype."
        )
    return dtypes.pop()


def _load_checkpoint_stage(
    pipeline_cls: type[DiffusionPipeline],
    settings: Settings,
    components: tuple[str, ...],
    excluded: dict[str, None],
) -> DiffusionPipeline:
    root = Path(settings.model_id)
    if not root.is_dir():
        root = Path(
            pipeline_cls.download(
                settings.model_id,
                local_files_only=settings.local_files_only,
                **excluded,
            )
        )
    index = pipeline_cls.load_config(root)
    loaded = {}
    for name in components:
        library, class_name = index[name]
        if library not in ("diffusers", "transformers"):
            raise ValueError(f"unsupported checkpoint component {name}: {library!r}")
        component_cls = getattr(import_module(library), class_name)
        folder = root / name
        loaded[name] = component_cls.from_pretrained(
            folder, torch_dtype=_checkpoint_dtype(folder, library)
        )
    return pipeline_cls.from_pretrained(root, **excluded, **loaded)


@contextmanager
def load_stage(settings: Settings, stage: str) -> Iterator[DiffusionPipeline]:
    import diffusers

    preset = settings.preset
    text_encoders = ("text_encoder",)
    tokenizers = ("tokenizer",)
    if preset.second_encoder:
        text_encoders += ("text_encoder_2",)
        tokenizers += ("tokenizer_2",)
    encoders = (*text_encoders, *tokenizers)
    if stage == "encode":
        exclude = ("transformer", "vae")
        components = text_encoders
        dtype = preset.encoder_dtype
    elif stage == "diffusion":
        exclude = (*encoders, "vae")
        components = ("transformer",)
        dtype = preset.transformer_dtype
    elif stage == "decode":
        exclude = (*encoders, "transformer")
        components = ("vae",)
        dtype = preset.vae_dtype
    else:
        raise ValueError(f"unknown inference stage: {stage}")

    pipeline_cls = getattr(diffusers, preset.pipeline)
    excluded = dict.fromkeys(exclude)
    if settings.checkpoint_precision:
        pipe = _load_checkpoint_stage(pipeline_cls, settings, components, excluded)
    else:
        pipe = pipeline_cls.from_pretrained(
            settings.model_id,
            torch_dtype=getattr(torch, settings.dtype or dtype),
            local_files_only=settings.local_files_only,
            **excluded,
        )
    try:
        pipe.to(settings.device)
        pipe.set_progress_bar_config(disable=True)
        if settings.model == "cogvideox" and stage == "encode":
            # Fail fast on corrupt text_encoder weights (see
            # check_cogvideox_text_encoder): one probe encode right after
            # load, before any real work is done.
            check_cogvideox_text_encoder(pipe, settings)
        if settings.model == "wan" and stage == "diffusion":
            pipe.scheduler = diffusers.UniPCMultistepScheduler(
                prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=5.0
            )
        if settings.model == "hunyuan_video" and stage == "diffusion":
            pipe.scheduler = diffusers.FlowMatchEulerDiscreteScheduler.from_config(
                pipe.scheduler.config, shift=7.0, use_dynamic_shifting=False
            )
        if settings.model == "hunyuan_video" and stage == "decode":
            pipe.vae.enable_tiling()
        yield pipe
    finally:
        if settings.cpu_offload:
            pipe.to("cpu", silence_dtype_warnings=True)


def move_embeddings(features: Mapping[str, Tensor | None], device: str) -> Embeddings:
    return {
        name: value.to(device) if value is not None else None
        for name, value in features.items()
    }


@torch.inference_mode()
def encode(pipe: DiffusionPipeline, settings: Settings, prompt: str) -> Embeddings:
    kwargs = dict(prompt=prompt, device=torch.device(settings.device))
    if settings.model == "flux":
        embeds, pooled, _ = pipe.encode_prompt(
            **kwargs, prompt_2=None, max_sequence_length=512
        )
        return {"prompt_embeds": embeds.cpu(), "pooled_prompt_embeds": pooled.cpu()}
    if settings.model == "qwen_image":
        embeds, mask = pipe.encode_prompt(**kwargs, max_sequence_length=512)
        return move_embeddings(
            {"prompt_embeds": embeds, "prompt_embeds_mask": mask}, "cpu"
        )
    if settings.model == "wan":
        embeds, _ = pipe.encode_prompt(
            **kwargs, max_sequence_length=512, do_classifier_free_guidance=False
        )
        return {"prompt_embeds": embeds.cpu()}
    if settings.model == "cogvideox":
        embeds, _ = pipe.encode_prompt(
            **kwargs, max_sequence_length=226, do_classifier_free_guidance=False
        )
        return {"prompt_embeds": embeds.cpu()}

    embeds, pooled, mask = pipe.encode_prompt(**kwargs, max_sequence_length=256)
    return move_embeddings(
        {
            "prompt_embeds": embeds,
            "pooled_prompt_embeds": pooled,
            "prompt_attention_mask": mask,
        },
        "cpu",
    )


def encode_negative(pipe: DiffusionPipeline, settings: Settings) -> Embeddings:
    prompt = settings.preset.negative_prompt
    if prompt is None:
        return {}
    return {
        f"negative_{key}": value
        for key, value in encode(pipe, settings, prompt).items()
    }


def cache_patch(pipe: DiffusionPipeline, settings: Settings):
    if settings.liteca is None:
        return nullcontext()
    return apply_patch(pipe, settings.liteca)


@torch.inference_mode()
def diffuse(
    pipe: DiffusionPipeline, settings: Settings, features: Embeddings, seed: int
) -> Tensor:
    preset = settings.preset
    device = torch.device(settings.device)
    generator = torch.Generator("cpu" if preset.seed_on_cpu else device).manual_seed(
        seed
    )
    embeddings = move_embeddings(features, settings.device)
    if settings.checkpoint_precision and settings.model in ("flux", "qwen_image"):
        # These pipelines prepare their latents in the dtype of prompt_embeds.
        embeddings = {
            name: value.to(pipe.transformer.dtype)
            if value is not None and value.is_floating_point()
            else value
            for name, value in embeddings.items()
        }
    kwargs: dict[str, object] = dict(embeddings)
    kwargs.update(
        width=settings.width,
        height=settings.height,
        num_inference_steps=settings.steps,
        guidance_scale=preset.guidance,
        generator=generator,
        output_type="latent",
        max_sequence_length=(
            226
            if settings.model == "cogvideox"
            else 256
            if settings.model == "hunyuan_video"
            else 512
        ),
    )
    if settings.frames is not None:
        kwargs["num_frames"] = settings.frames
    if settings.model in ("qwen_image", "hunyuan_video"):
        kwargs["true_cfg_scale"] = preset.true_cfg
    wan_autocast = (
        settings.model == "wan" and settings.formal_precision and device.type == "cuda"
    )
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=wan_autocast):
        output = pipe(**kwargs, return_dict=False)[0]
    return output.cpu()


@torch.inference_mode()
def decode(pipe: DiffusionPipeline, settings: Settings, latent: Tensor):
    latent = latent.to(settings.device)
    vae = pipe.vae
    config = vae.config
    if settings.frames is None:
        latent = pipe._unpack_latents(
            latent, settings.height, settings.width, pipe.vae_scale_factor
        )
    if settings.model == "cogvideox":
        # CogVideoX keeps latents as [B, F, C, H, W]; the VAE wants [B, C, F, H, W].
        latent = latent.permute(0, 2, 1, 3, 4)
    if settings.model in ("qwen_image", "wan"):
        latent = latent.to(vae.dtype)
        mean = latent.new_tensor(config.latents_mean).view(1, -1, 1, 1, 1)
        std = latent.new_tensor(config.latents_std).view(1, -1, 1, 1, 1)
        if settings.model == "qwen_image":
            latent = latent * std + mean
        else:
            latent = latent / std.reciprocal() + mean
    else:
        latent = (latent / config.scaling_factor) + (config.get("shift_factor") or 0)
        latent = latent.to(vae.dtype)

    decoded = vae.decode(latent, return_dict=False)[0]
    if settings.frames is not None:
        return pipe.video_processor.postprocess_video(decoded, output_type="np")[0]
    if settings.model == "qwen_image":
        decoded = decoded[:, :, 0]
    return pipe.image_processor.postprocess(decoded, output_type="pil")[0]


@contextmanager
def atomic_output(path: Path, *, overwrite: bool = True) -> Iterator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        if overwrite:
            temporary.replace(path)
        else:
            try:
                os.link(temporary, path)
            except FileExistsError:
                pass
    finally:
        temporary.unlink(missing_ok=True)


def save_image_or_video(
    path: Path, result, settings: Settings, *, overwrite: bool = True
) -> None:
    with atomic_output(path, overwrite=overwrite) as temporary:
        if settings.frames is None:
            result.save(temporary)
        else:
            from diffusers.utils import export_to_video

            export_to_video(result, str(temporary), fps=settings.preset.fps)
