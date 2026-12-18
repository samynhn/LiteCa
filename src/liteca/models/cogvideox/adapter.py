# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""CogVideoX text-to-video gate and readout bindings.

CogVideoX differs from Wan in three ways that shape this adapter:

- Each block has one joint self-attention (``attn1`` over concatenated
  text + video tokens) and one feed-forward (``ff`` on the same packed
  tokens); there is no cross-attention block and no ``scale_shift_table``.
- The AdaLN gates come from each block's own ``CogVideoXLayerNormZero``
  (``norm1`` for attention, ``norm2`` for the feed-forward), whose linear
  layer maps the timestep embedding to six chunks; the gate is chunk 2.
  ``GateProjection`` already evaluates exactly that projection.
- The pipeline makes a single CFG call per step with the cond/uncond batch
  concatenated (``cache_context("cond_uncond")``), so this adapter declares
  a single ``("cond",)`` branch: the framework sees one denoiser call per
  step, with batch size 1 or 2.
- The transformer ends with a plain ``norm_final`` LayerNorm before the
  AdaLayerNorm ``norm_out`` and ``proj_out``; the readout composes all
  three (unlike Flux/HunyuanVideo, which have no ``norm_final``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from torch import Tensor, nn
from torch.nn import functional as F

from liteca.bindings.model import (
    BlockBinding,
    BlockLayout,
    FeatureTap,
    GateProjection,
    ModelInputs,
    tensor_arg,
)
from liteca.bindings.readout import layer_norm_readout_jvp
from liteca.errors import IntegrationNotImplementedError


@dataclass(frozen=True)
class _CogVideoXReadout:
    norm_final: nn.LayerNorm
    norm_out: nn.Module  # AdaLayerNorm, chunk_dim=1 -> (shift, scale)
    projection: nn.Linear
    embedding: Tensor  # temb for this step

    def evaluate(self, hidden: Tensor) -> Tensor:
        hidden = self.norm_final(hidden)
        return self.projection(self.norm_out(hidden, temb=self.embedding))

    def jvp_at(self, full_hidden: Tensor, direction: Tensor) -> Tensor:
        # Tangent through the plain final LayerNorm (no conditioning).
        hidden = full_hidden.float()
        vector = direction.float()
        centered = hidden - hidden.mean(-1, keepdim=True)
        inv_std = (
            centered.square().mean(-1, keepdim=True) + self.norm_final.eps
        ).rsqrt()
        normalized = centered * inv_std
        tangent = vector - vector.mean(-1, keepdim=True)
        tangent = (
            tangent - normalized * (normalized * vector).mean(-1, keepdim=True)
        ) * inv_std
        if self.norm_final.weight is not None:
            tangent = tangent * self.norm_final.weight.float()
        # Tangent through AdaLayerNorm (chunk_dim=1: chunks are shift, scale)
        # plus the output projection. The first stage runs in float32, so
        # cast the final-norm weights instead of feeding fp16 weights a
        # float32 tensor.
        _, scale = self.norm_out.linear(
            self.norm_out.silu(self.embedding)
        ).chunk(2, dim=1)
        final_hidden = F.layer_norm(
            hidden,
            self.norm_final.normalized_shape,
            self.norm_final.weight.float()
            if self.norm_final.weight is not None
            else None,
            self.norm_final.bias.float()
            if self.norm_final.bias is not None
            else None,
            self.norm_final.eps,
        )
        return layer_norm_readout_jvp(
            final_hidden,
            tangent,
            self.norm_out.norm,
            scale[:, None],
            self.projection,
        )


class CogVideoXAdapter:
    reference_precision = None
    stream = "video"
    branches = ("cond",)
    shared_gate_basis = True
    base_gates = ()

    def __init__(self, model: nn.Module):
        if getattr(model, "ofs_embedding", None) is not None:
            raise IntegrationNotImplementedError(
                "LiteCa CogVideoX supports text-to-video without offset embeddings"
            )
        if not getattr(model, "transformer_blocks", None):
            raise IntegrationNotImplementedError(
                "LiteCa CogVideoX requires transformer blocks"
            )
        self.model = model
        # Block forward returns (hidden_states, encoder_hidden_states):
        # video first, text second.
        layout = BlockLayout(context_arg="encoder_hidden_states", output_index=0)
        self.blocks = tuple(
            BlockBinding(block, layout) for block in model.transformer_blocks
        )
        self.features = tuple(
            tap
            for block in model.transformer_blocks
            for tap in (
                # Joint self-attention returns (video, text); take video.
                FeatureTap(block.attn1, output_index=0),
                # Feed-forward runs on packed [text; video] tokens; the
                # video part is the packed suffix after the text tokens.
                FeatureTap(block.ff, packed_prefix=True),
            )
        )
        self._gates = tuple(
            GateProjection(norm, 6, (2,))
            for block in model.transformer_blocks
            for norm in (block.norm1, block.norm2)
        )

    def model_inputs(self, inputs: Mapping[str, object]) -> ModelInputs:
        latent = tensor_arg(inputs, "hidden_states")
        timestep = tensor_arg(inputs, "timestep")
        context = tensor_arg(inputs, "encoder_hidden_states")
        if (
            latent.shape[0] not in (1, 2)
            or timestep.shape != (latent.shape[0],)
            or inputs.get("attention_kwargs")
            or getattr(self.model, "peft_config", None)
        ):
            raise IntegrationNotImplementedError(
                "LiteCa CogVideoX supports text-to-video at batch size 1 or 2 "
                "(one CFG call) with standard attention"
            )
        return ModelInputs(timestep, latent, context.shape[1], (context,))

    def to_model_timestep(self, timesteps: Tensor, inputs: ModelInputs) -> Tensor:
        result = timesteps.to(inputs.timestep)
        if result.numel() == 1:
            return result.expand(inputs.timestep.shape)
        return result

    def _time_embedding(self, timesteps: Tensor, inputs: ModelInputs) -> Tensor:
        embedding = self.model.time_embedding(
            self.model.time_proj(self.to_model_timestep(timesteps, inputs)).to(
                inputs.latent.dtype
            )
        )
        return embedding.to(inputs.conditioning[0].dtype)

    def gate_table(self, timesteps: Tensor, inputs: ModelInputs) -> tuple[Tensor, ...]:
        embedding = self._time_embedding(timesteps, inputs)
        return tuple(
            gate
            for projection in self._gates
            for gate in projection.extract(embedding)
        )

    def readout(
        self,
        block_inputs: Mapping[str, object],
        *,
        model_inputs: ModelInputs | None = None,
    ) -> _CogVideoXReadout:
        return _CogVideoXReadout(
            self.model.norm_final,
            self.model.norm_out,
            self.model.proj_out,
            tensor_arg(block_inputs, "temb"),
        )
