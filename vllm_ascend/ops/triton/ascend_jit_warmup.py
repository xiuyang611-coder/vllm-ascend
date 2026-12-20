# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Ascend base class for the shared vLLM JIT-warmup kernel framework.

``VllmTritonJitKernel`` (vllm/model_executor/warmup) gates parallel warmup
compilation behind ``current_platform.is_cuda()``. On Ascend the same
``compile_triton_warmup`` pool (one ThreadPoolExecutor plus
``triton.AsyncCompileMode``) drives the CANN compiler instead; whether a
CANN build tolerates concurrent compiles is a deployment property, so the
gate here mirrors upstream minus the CUDA check. If a CANN build turns out
to be unsafe under concurrency, ``VLLM_TRITON_JIT_WARMUP_NUM_THREADS=1``
falls back to serial warmup with no code change.

On Ascend a compiled Triton kernel also builds its host launcher (a C++
extension) and loads the kernel binary lazily inside
``CompiledKernel._init_handles()``. ``JITFunction.warmup(...)`` only
compiles the kernel and ``VllmTritonJitKernel.launch`` drops the returned
``CompiledKernel``, so ``init_warmup_handles`` runs ``_init_handles()`` on
the warmed kernels once the warmup pool has finalized them, moving the
launcher builds from the first request into startup.
"""

from __future__ import annotations

from typing import TypeVar

import torch
from vllm import envs
from vllm.model_executor.warmup.jit_warmup_triton_helper import VllmTritonJitKernel
from vllm.triton_utils import triton

CompileKeyT = TypeVar("CompileKeyT")


class AscendTritonJitKernel(VllmTritonJitKernel[CompileKeyT]):
    """``VllmTritonJitKernel`` with the parallel-compile gate opened for CANN."""

    @property
    def supports_parallel_compile(self) -> bool:
        return (
            not self._run_autotune
            and getattr(triton, "AsyncCompileMode", None) is not None
            and envs.VLLM_TRITON_JIT_WARMUP_NUM_THREADS > 1
        )

    def init_warmup_handles(self) -> None:
        """Initialize the compiled kernels cached on the current device.

        A Triton ``CompiledKernel`` materializes its host launcher and loads
        its kernel binary in ``_init_handles``. Warmup compiles the kernel
        but never calls it, so run it once the warmup pool has finalized the
        compiled kernels. Only the current device's cache is initialized:
        ``_init_handles`` loads onto the current device.
        """
        device_caches = getattr(getattr(self, "kernel", None), "device_caches", None)
        if not isinstance(device_caches, dict) or not device_caches:
            return
        cache = device_caches.get(torch.npu.current_device())
        kernel_cache = cache[0] if cache else None
        if not isinstance(kernel_cache, dict):
            return
        for compiled in kernel_cache.values():
            if getattr(compiled, "_run", None) is None and hasattr(compiled, "_init_handles"):
                compiled._init_handles()
