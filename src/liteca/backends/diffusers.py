# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Diffusers scheduler and CFG lifecycle for the shared denoising region."""

from collections.abc import Callable
from contextlib import contextmanager
from functools import wraps

from liteca.backends.model_hooks import (
    PATCH_ATTRIBUTE,
    RegisterForward,
    bind_model,
    replace_instance,
)
from liteca.bindings.model import Scheduler
from liteca.errors import IntegrationNotImplementedError
from liteca.framework.assembly import Assembly
from liteca.framework.denoising import DenoisingRegion
from liteca.handle import PatchHandle


class _DiffusersRun:
    def __init__(self, scheduler: Scheduler, region: DenoisingRegion):
        self.region = region
        self.scheduler = scheduler
        additional = (
            region.packed_adapter.additional_schedulers if region.packed_adapter else ()
        )
        self.schedulers = (scheduler, *additional)
        self.advanced: set[int] = set()

    def reset(self) -> None:
        self.advanced.clear()
        self.region.reset()

    def step_index(self) -> int:
        # The Scheduler protocol allows step_index to be None, and some
        # schedulers (CogVideoX DDIM/DPM) do not expose the attribute at all.
        # Fall back to the number of completed LiteCa steps. NOTE: this must
        # NOT count denoiser calls — pipelines such as Wan and Qwen call the
        # denoiser twice per scheduler step (cond + uncond/neg), so a
        # per-call counter makes the second call look like the next step and
        # trips the wrapper's step check (IntegrationNotImplementedError on
        # the first diffusion step). Single-call pipelines (FLUX, Hunyuan,
        # CogVideoX) behave identically either way.
        native = getattr(self.scheduler, "step_index", None)
        if native is not None:
            step = native or 0
        else:
            step = self.region.expected_step
        if any(
            len(scheduler.timesteps) != len(self.scheduler.timesteps)
            or (getattr(scheduler, "step_index", None) or 0) != step
            for scheduler in self.schedulers[1:]
        ):
            raise RuntimeError("LiteCa schedulers are out of sync")
        return step

    def cache_context(self, original_cache_context: Callable) -> Callable:
        @wraps(original_cache_context)
        @contextmanager
        def wrapped(name, *args, **kwargs):
            token = self.region.branch_context.set(name)
            try:
                with original_cache_context(name, *args, **kwargs):
                    yield
            finally:
                self.region.branch_context.reset(token)

        return wrapped

    def configure_schedule(self, original_set_timesteps: Callable) -> Callable:
        @wraps(original_set_timesteps)
        def wrapped(*args, **kwargs):
            with self.region.lock:
                self.reset()
                result = original_set_timesteps(*args, **kwargs)
                self.region.begin(
                    self.scheduler.timesteps, getattr(self.scheduler, "sigmas", None)
                )
                return result

        return wrapped

    def scheduler_step(self, scheduler: Scheduler, original_step: Callable) -> Callable:
        @wraps(original_step)
        def wrapped(*args, **kwargs):
            with self.region.lock:
                try:
                    self.region.validate_branches()
                    if id(scheduler) in self.advanced:
                        raise RuntimeError(
                            "a scheduler already advanced this LiteCa step"
                        )
                    last = len(self.advanced) + 1 == len(self.schedulers)
                    prepared = self.region.prepare_step() if last else None
                    result = original_step(*args, **kwargs)
                    native_index = getattr(scheduler, "step_index", None)
                    if (
                        native_index is not None
                        and native_index != self.region.expected_step + 1
                    ):
                        raise RuntimeError("scheduler must advance by one LiteCa step")
                    if prepared is None:
                        self.advanced.add(id(scheduler))
                    else:
                        self.region.commit_step(prepared)
                        self.advanced.clear()
                    return result
                except BaseException:
                    self.reset()
                    raise

        return wrapped


def install(pipeline: object, assembly: Assembly) -> PatchHandle:
    return install_transformer(getattr(pipeline, "scheduler"), assembly)


def install_transformer(
    scheduler: Scheduler,
    assembly: Assembly,
    *,
    register_forward: RegisterForward | None = None,
) -> PatchHandle:
    model = assembly.adapter.model
    region = DenoisingRegion(assembly)
    run = _DiffusersRun(scheduler, region)
    if any(hasattr(instance, PATCH_ATTRIBUTE) for instance in (model, *run.schedulers)):
        raise RuntimeError("a LiteCa patch is already installed")
    if (
        getattr(model, "is_cache_enabled", False)
        or getattr(model, "_cache_config", None) is not None
    ):
        raise IntegrationNotImplementedError(
            "disable the existing Diffusers cache before applying LiteCa"
        )
    cleanup: list[Callable[[], None]] = []

    def close() -> None:
        with region.lock:
            run.reset()
            for restore in reversed(cleanup):
                restore()
            cleanup.clear()

    try:
        bind_model(region, run.step_index, cleanup, register_forward=register_forward)
        for instance in run.schedulers:
            cleanup.append(replace_instance(instance, PATCH_ATTRIBUTE, region))
        if len(region.adapter.branches) > 1:
            original = getattr(model, "cache_context")
            cleanup.append(
                replace_instance(model, "cache_context", run.cache_context(original))
            )
        cleanup.append(
            replace_instance(
                scheduler,
                "set_timesteps",
                run.configure_schedule(scheduler.set_timesteps),
            )
        )
        for participant in run.schedulers:
            cleanup.append(
                replace_instance(
                    participant,
                    "step",
                    run.scheduler_step(participant, participant.step),
                )
            )
    except BaseException:
        close()
        raise

    return PatchHandle(close)
