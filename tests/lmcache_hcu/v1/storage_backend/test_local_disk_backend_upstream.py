# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.
# Based on LMCache-Ascend v0.3.12 (58e0aef462eda7c451f84735b277b35e02dce227).
"""Reuse upstream LocalDiskBackend tests with LMCache-HCU runtime patches active."""
from __future__ import annotations

# Standard
import asyncio

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.memory_management import MemoryFormat
from lmcache.v1.pin_monitor import PinMonitor
import lmcache_hcu  # noqa: F401  # Importing applies LMCache-HCU runtime patches.
import lmcache.v1.storage_backend.local_disk_backend as local_disk_backend_mod


class _SynchronousExecutor:
    """Small executor replacement for upstream init-only local disk tests."""

    def __init__(self, loop, max_workers=4):
        self.loop = loop
        self.max_workers = max_workers

    async def submit_job(self, task, *args, **kwargs):
        kwargs.pop("priority", None)
        return task(*args, **kwargs)

    def shutdown(self, wait=True):
        pass


@pytest.fixture(autouse=True)
def disable_local_disk_async_workers(monkeypatch):
    """Avoid leaking upstream LocalDiskWorker coroutines in reuse tests."""
    monkeypatch.setattr(
        local_disk_backend_mod,
        "AsyncPQThreadPoolExecutor",
        _SynchronousExecutor,
    )

# Reuse upstream tests.
from lmcache_tests.v1.storage_backend.test_local_disk_backend import (  # noqa: F401
    TestLocalDiskBackend,
    async_loop,
    create_test_key,
    local_cpu_backend,
    local_disk_backend,
    temp_disk_path,
)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("prefetch", [False, True])
def test_disk_round_trip_preserves_layout(
    local_disk_backend, async_loop, grouped, prefetch, monkeypatch
):
    backend = local_disk_backend
    if prefetch:
        # An engine normally supplies the monitor used by MemoryObj.pin().
        monitor = PinMonitor(backend.local_cpu_backend.config)
        monkeypatch.setattr(PinMonitor, "_instance", monitor)
    key = create_test_key()
    shapes = [torch.Size((1, 2, 256, 128))]
    dtypes = [torch.bfloat16]
    if grouped:
        shapes.append(torch.Size((1, 2, 256, 656)))
        dtypes.append(torch.uint8)
    shape = shapes if grouped else shapes[0]
    dtype = dtypes if grouped else dtypes[0]
    src = backend.local_cpu_backend.allocate(shape, dtype, MemoryFormat.KV_MLA_FMT)
    assert src is not None
    dst = None
    try:
        for i in range(len(shapes)):
            src.get_tensor(i).fill_(i + 1)
        done = asyncio.Event()
        backend.submit_put_task(key, src, lambda _: done.set())
        async_loop.run_until_complete(asyncio.wait_for(done.wait(), timeout=5))

        assert backend.dict[key].shape == shape
        assert backend.dict[key].dtype == dtype
        assert src.metadata.shape == shapes[0]
        assert src.metadata.dtype == dtypes[0]
        if prefetch:
            (dst,) = async_loop.run_until_complete(
                backend.batched_get_non_blocking("test", [key])
            )
        else:
            dst = backend.get_blocking(key)
        assert dst is not None
        assert dst.get_shapes() == shapes
        assert dst.get_dtypes() == dtypes
        for i in range(len(shapes)):
            assert torch.equal(dst.get_tensor(i), src.get_tensor(i))
    finally:
        src.ref_count_down()
        if dst is not None:
            if prefetch:
                dst.unpin()
            dst.ref_count_down()
