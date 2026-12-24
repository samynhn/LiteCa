# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Diffusers model CPU offload with tiny random models."""

import pytest
import torch
from diffusers import (
    FlowMatchEulerDiscreteScheduler,
    FluxPipeline,
    FluxTransformer2DModel,
    UniPCMultistepScheduler,
    WanPipeline,
    WanTransformer3DModel,
)

from liteca import LiteCaConfig, apply_patch

CONFIG = LiteCaConfig(warmup_steps=3, refresh_interval=5, max_order=1)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="model offload needs CUDA"
)


def make_flux():
    transformer = FluxTransformer2DModel(
        patch_size=1,
        in_channels=4,
        num_layers=2,
        num_single_layers=2,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=32,
        pooled_projection_dim=32,
        axes_dims_rope=(4, 4, 8),
        guidance_embeds=True,
    )
    return FluxPipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(),
        vae=None,
        text_encoder=None,
        tokenizer=None,
        text_encoder_2=None,
        tokenizer_2=None,
        transformer=transformer.eval(),
    )


def make_wan():
    transformer = WanTransformer3DModel(
        num_attention_heads=2,
        attention_head_dim=12,
        in_channels=4,
        out_channels=4,
        text_dim=16,
        freq_dim=32,
        ffn_dim=32,
        num_layers=2,
        rope_max_seq_len=32,
    )
    return WanPipeline(
        tokenizer=None,
        text_encoder=None,
        vae=None,
        transformer=transformer.eval(),
        scheduler=UniPCMultistepScheduler(
            prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=5.0
        ),
    )


def make_pipeline(name):
    torch.manual_seed(0)
    pipe = {"flux": make_flux, "wan": make_wan}[name]()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate(pipe):
    generator = torch.Generator().manual_seed(1)

    def embeds(*shape):
        return torch.randn(*shape, generator=generator).cuda()

    if isinstance(pipe, FluxPipeline):
        kwargs = dict(
            prompt_embeds=embeds(1, 6, 32),
            pooled_prompt_embeds=embeds(1, 32),
            height=64,
            width=64,
        )
    else:
        kwargs = dict(
            prompt_embeds=embeds(1, 6, 16),
            negative_prompt_embeds=embeds(1, 6, 16),
            height=32,
            width=32,
            num_frames=5,
        )
    return pipe(
        **kwargs,
        num_inference_steps=20,
        guidance_scale=4.0,
        generator=generator,
        output_type="latent",
        return_dict=False,
    )[0]


@pytest.mark.parametrize("offload_first", [True, False])
@pytest.mark.parametrize("name", ["flux", "wan"])
def test_model_cpu_offload(name, offload_first):
    pipe = make_pipeline(name).to("cuda")
    reference = generate(pipe)
    with apply_patch(pipe, CONFIG):
        cached = generate(pipe)
    assert not torch.equal(cached, reference)

    pipe = make_pipeline(name)
    if offload_first:
        pipe.enable_model_cpu_offload()
        handle = apply_patch(pipe, CONFIG)
    else:
        handle = apply_patch(pipe, CONFIG)
        pipe.enable_model_cpu_offload()
    torch.testing.assert_close(generate(pipe), cached)
    torch.testing.assert_close(generate(pipe), cached)

    handle.close()
    torch.testing.assert_close(generate(pipe), reference)
    assert pipe.transformer.device.type == "cpu"
    with apply_patch(pipe, CONFIG):
        torch.testing.assert_close(generate(pipe), cached)
