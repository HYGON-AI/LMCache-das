# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Reuse upstream LMCache functional tests."""

from lmcache_tests.v1.platform.test_cache_context_dispatch import (
    isolated_registry,
    test_dispatches_by_cpu_device_type,
    test_dispatches_by_cuda_device_type,
    test_empty_kv_caches_raises,
    test_mixed_device_types_raises,
    test_unregistered_device_type_raises,
)
