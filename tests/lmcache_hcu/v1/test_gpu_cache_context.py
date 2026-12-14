# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Reuse upstream LMCache functional tests."""

from lmcache_tests.v1.platform.test_gpu_cache_context import (
    TestGPUCacheContextBlocks,
    TestGPUCacheContextBuffers,
    TestGPUCacheContextPointers,
    TestGPUCacheContextReportStatus,
    TestTempGPUBufferCacheSize,
    TestTempGPUBufferConstruction,
    TestTempGPUBufferKernelGroupBuffer,
    TestTempGPUBufferObjectGroupBuffer,
    TestTempGPUBufferShapeDtype,
    pytestmark,
)
