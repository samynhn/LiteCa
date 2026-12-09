# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Opt-in Diffusers pipeline and scheduler bindings."""

from collections.abc import Callable
from dataclasses import dataclass

from liteca.bindings.model import ModelAdapter
from liteca.errors import IntegrationNotImplementedError
from liteca.models.cogvideox.adapter import CogVideoXAdapter
from liteca.models.flux.adapter import FluxAdapter
from liteca.models.hunyuan_video.adapter import HunyuanVideoAdapter
from liteca.models.minimax_h3.adapter import MiniMaxH3Adapter
from liteca.models.qwen_image.adapter import QwenImageAdapter
from liteca.models.wan.adapter import WanAdapter

_FLOW_MATCH_EULER = "FlowMatchEulerDiscreteScheduler"


@dataclass(frozen=True)
class _Binding:
    transformer: str
    adapter: Callable[..., ModelAdapter]
    schedulers: tuple[str, ...] = (_FLOW_MATCH_EULER,)
    additional_schedulers: tuple[str, ...] = ()


_BINDINGS = {
    "FluxPipeline": _Binding("FluxTransformer2DModel", FluxAdapter),
    "CogVideoXPipeline": _Binding(
        "CogVideoXTransformer3DModel",
        CogVideoXAdapter,
        ("CogVideoXDDIMScheduler", "CogVideoXDPMScheduler"),
    ),
    "QwenImagePipeline": _Binding("QwenImageTransformer2DModel", QwenImageAdapter),
    "MiniMaxH3ModularPipeline": _Binding(
        "MiniMaxH3Transformer3DModel",
        MiniMaxH3Adapter,
        ("MiniMaxH3Scheduler",),
        additional_schedulers=("audio_scheduler",),
    ),
    "WanPipeline": _Binding(
        "WanTransformer3DModel",
        WanAdapter,
        (_FLOW_MATCH_EULER, "UniPCMultistepScheduler"),
    ),
    "HunyuanVideoPipeline": _Binding(
        "HunyuanVideoTransformer3DModel", HunyuanVideoAdapter
    ),
}


def adapter_for(pipeline: object) -> ModelAdapter:
    pipeline_name = type(pipeline).__name__
    binding = _BINDINGS.get(pipeline_name)
    if binding is None:
        raise IntegrationNotImplementedError(
            f"LiteCa supports these Diffusers pipelines: {', '.join(_BINDINGS)}"
        )

    try:
        import diffusers

        pipeline_type = getattr(diffusers, pipeline_name)
        transformer_type = getattr(diffusers, binding.transformer)
        schedulers = tuple(getattr(diffusers, name) for name in binding.schedulers)
    except (ImportError, AttributeError) as error:
        raise IntegrationNotImplementedError(
            f"installed Diffusers does not provide the {pipeline_name} binding"
        ) from error

    transformer = getattr(pipeline, "transformer", None)
    if type(pipeline) is not pipeline_type or type(transformer) is not transformer_type:
        raise IntegrationNotImplementedError(
            f"LiteCa requires {pipeline_name} with {binding.transformer}"
        )
    instances = tuple(
        getattr(pipeline, name, None)
        for name in ("scheduler", *binding.additional_schedulers)
    )
    if any(type(instance) not in schedulers for instance in instances):
        raise IntegrationNotImplementedError(
            f"LiteCa supports {', '.join(binding.schedulers)} for {pipeline_name}"
        )
    if (
        getattr(pipeline, "transformer_2", None) is not None
        or getattr(getattr(pipeline, "config", None), "boundary_ratio", None)
        is not None
        or getattr(getattr(pipeline, "config", None), "expand_timesteps", False)
    ):
        raise IntegrationNotImplementedError(
            "LiteCa requires one transformer and one timestep per sample"
        )
    if len({id(instance) for instance in instances}) != len(instances):
        raise IntegrationNotImplementedError(
            "LiteCa requires distinct scheduler instances"
        )
    adapter = binding.adapter(transformer, *instances[1:])
    if len(adapter.branches) > 1 and not callable(
        getattr(transformer, "cache_context", None)
    ):
        raise IntegrationNotImplementedError(
            f"LiteCa requires {pipeline_name} with CFG cache contexts"
        )
    return adapter
