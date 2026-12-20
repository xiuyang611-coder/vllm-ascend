# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for Ascend warmup host-launcher preparation."""

import importlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

# The package __init__ re-exports the function of the same name, so resolve
# the module explicitly.
kw = importlib.import_module("vllm_ascend.model_executor.warmup.kernel_warmup")


class _CompiledKernel:
    def __init__(self):
        self._run = None
        self.module = None
        self.init_calls = 0

    def _init_handles(self):
        self.init_calls += 1
        self._run = object()
        self.module = object()


class _HarnessKernel(AscendTritonJitKernel):
    """Minimal concrete wrapper covering the warmup handle initialization."""

    def get_warmup_keys(self, *args, **kwargs):
        return []

    def warmup_inputs(self, compile_key):
        return {}


def _owner(device_caches):
    owner = _HarnessKernel()
    owner.kernel = SimpleNamespace(device_caches=device_caches)
    return owner


def _current_device(device: int):
    return patch.object(torch.npu, "current_device", create=True, return_value=device)


def test_init_warmup_handles_initializes_the_current_device_once():
    fresh, ready, other_device = _CompiledKernel(), _CompiledKernel(), _CompiledKernel()
    ready._run = object()
    owner = _owner(
        {
            0: ({"fresh": fresh, "ready": ready}, None, None, None, None),
            1: ({"other": other_device}, None, None, None, None),
        }
    )
    with _current_device(0):
        owner.init_warmup_handles()
        owner.init_warmup_handles()
    assert (fresh.init_calls, ready.init_calls, other_device.init_calls) == (1, 0, 0)


def test_init_warmup_handles_skips_foreign_or_missing_caches():
    untouched = _CompiledKernel()
    owner = _HarnessKernel()
    owner.init_warmup_handles()
    owner.kernel = SimpleNamespace(device_caches={1: ({"k": untouched}, None, None, None, None)})
    with _current_device(0):
        owner.init_warmup_handles()
    owner.kernel = SimpleNamespace(device_caches={0: (["not-a-dict"], None, None, None, None)})
    with _current_device(0):
        owner.init_warmup_handles()
    assert untouched.init_calls == 0


def test_kernel_warmup_initializes_ascend_handles_after_registry_warmup():
    from tests.ut.model_executor.warmup.helpers import make_mock_worker

    worker = make_mock_worker()
    registry = worker.model_runner.jit_warmup_registry
    fresh = _CompiledKernel()
    owner = _owner({0: ({"fresh": fresh}, None, None, None, None)})
    registry._registrations[owner] = [((), {})]
    registry.warmup = MagicMock()
    with (
        _current_device(0),
        patch.object(kw, "_register_dcp_warmup", return_value=None),
        patch.object(kw, "_register_dspark_swa_indices_warmup", return_value=0),
    ):
        kw.kernel_warmup(worker)
    registry.warmup.assert_called_once()
    assert fresh.init_calls == 1
