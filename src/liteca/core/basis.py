# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Centered temporal SVD via a small time-by-time Gram matrix."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class GateBasis:
    """Weights are [D, *gate_shape] per module; coordinates are [T, D].

    D=K for global scope and D=K*number_of_streams for per_stream scope.
    Numerically dead components are zero-padded to preserve the requested budget.
    """

    module_weights: tuple[Tensor, ...]
    coordinates: Tensor
    rank_scope: str
    means: tuple[Tensor, ...]
    direction_streams: tuple[str, ...]


@torch.no_grad()
def build_basis(
    gate_table: Tensor | Sequence[Tensor],
    *,
    gate_rank: int,
    rank_scope: str = "per_stream",
    stream_ids: Sequence[str] | None = None,
    compute_dtype: torch.dtype = torch.float64,
) -> GateBasis:
    """Factor gates supplied as [T, M, ...] or one [T, ...] tensor per module.

    FP64 is the explicit reference profile. FP32 is available for a separately
    validated execution profile. No model names or offline statistics are used.
    """
    if type(gate_rank) is not int or gate_rank < 0:
        raise ValueError("gate_rank must be a nonnegative integer")
    if rank_scope not in ("per_stream", "global"):
        raise ValueError("rank_scope must be per_stream or global")
    if compute_dtype not in (torch.float32, torch.float64):
        raise ValueError("basis computation requires float32 or float64")
    if isinstance(gate_table, Tensor):
        if gate_table.ndim < 2:
            raise ValueError("a gate table must have time and module axes")
        modules = tuple(gate_table.unbind(1))
    else:
        modules = tuple(gate_table)
    if not modules or any(
        not isinstance(part, Tensor) or part.ndim < 1 for part in modules
    ):
        raise ValueError("provide at least one time-indexed gate tensor")
    steps, device = modules[0].shape[0], modules[0].device
    if steps < 1:
        raise ValueError("the gate trajectory must contain a timestep")
    for part in modules:
        if (
            not part.is_floating_point()
            or part.shape[0] != steps
            or part.device != device
            or part.numel() == 0
            or not bool(torch.isfinite(part).all())
        ):
            raise ValueError(
                "gate tensors must be finite floating tensors "
                "sharing time axis and device"
            )
    labels = tuple(stream_ids) if stream_ids is not None else None
    if labels is not None and (
        len(labels) != len(modules)
        or any(not isinstance(s, str) or not s for s in labels)
    ):
        raise ValueError("stream_ids must name the stream of every module")
    if rank_scope == "per_stream":
        if labels is None:
            if len(modules) != 1:
                raise ValueError(
                    "per_stream scope requires explicit stream_ids for multiple modules"
                )
            labels = ("default",)
        groups = tuple(dict.fromkeys(labels))
    else:
        labels, groups = ("global",) * len(modules), ("global",)
    count = gate_rank * len(groups)
    means = tuple(part.to(compute_dtype).mean(0) for part in modules)
    weights = [
        torch.zeros((count, *part.shape[1:]), dtype=compute_dtype, device=device)
        for part in modules
    ]
    coordinates = torch.zeros((steps, count), dtype=compute_dtype, device=device)
    for group_index, group in enumerate(groups):
        if gate_rank == 0:
            break
        members = [i for i, label in enumerate(labels) if label == group]
        # PPU-ZW810E workaround: float64 GEMM and eigh both abort on this
        # card; build the Gram matrix and run eigh on CPU. The centered
        # gates are kept to reuse for the projection below.
        gram = torch.zeros((steps, steps), dtype=compute_dtype)
        centered_cpu = {}
        for i in members:
            centered = (modules[i].to(compute_dtype) - means[i]).reshape(steps, -1)
            centered_cpu[i] = centered.cpu()
            gram.add_(centered_cpu[i] @ centered_cpu[i].T)
        eigenvalues, eigenvectors = torch.linalg.eigh(gram)
        eigenvalues = eigenvalues.to(device)
        eigenvectors = eigenvectors.to(device)
        largest = float(eigenvalues[-1].clamp_min(0))
        threshold = torch.finfo(compute_dtype).eps * steps * largest
        chosen = torch.nonzero(eigenvalues > threshold).flatten().flip(0)[:gate_rank]
        live = len(chosen)
        if live == 0:
            continue
        singular = eigenvalues[chosen].sqrt()
        temporal = eigenvectors[:, chosen]
        # A stable sign convention helps traces; repeated eigenspaces may still rotate.
        pivots = temporal.abs().argmax(0)
        signs = temporal[pivots, torch.arange(live, device=device)].sign()
        temporal = temporal * signs
        start = group_index * gate_rank
        coordinates[:, start : start + live] = temporal * singular
        for i in members:
            # PPU-ZW810E workaround: same float64 GEMM issue as the Gram
            # matrix above; project on CPU, then copy the result back.
            projected = (temporal.cpu().T @ centered_cpu[i]) / singular.cpu()[:, None]
            weights[i][start : start + live] = projected.reshape(
                live, *modules[i].shape[1:]
            )
    return GateBasis(
        tuple(weights),
        coordinates,
        rank_scope,
        means,
        tuple(group for group in groups for _ in range(gate_rank)),
    )
