# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.
"""Reuses upstream LMCache cache engine tests against LMCache-HCU runtime patches.

These tests exercise the patched cache engine through upstream store/retrieve,
prefetch, eviction, builder, and lifecycle scenarios instead of only checking
that monkey-patched symbols were rebound.
"""
# ruff: noqa: F401
from __future__ import annotations

# Third Party
import pytest
import torch

# First Party
import lmcache_hcu  # noqa: F401  # Importing applies LMCache-HCU runtime patches.

# Third Party
from lmcache_tests.v1.test_cache_engine import (
    test_builder,
    test_builder_destroy,
    test_builder_destroy_multiple_instances,
    test_force_store_wait,
    test_paged_hierarchy_retrieve,
    test_paged_mem_leak,
    test_paged_mixed_retrieve,
    test_paged_prefetch_retrieve,
    test_paged_retrieve_after_eviction,
    test_paged_same_retrieve_store,
    test_paged_store_kv_tensors_mask,
    test_paged_store_offset,
)
from lmcache_tests.v1.test_cache_engine import (
    test_paged_retrieve_prefix as original_paged_retrieve_prefix,
)


@pytest.mark.parametrize("chunk_size", [128, 256])
@pytest.mark.parametrize("backend", ["cpu", "local_disk", "remote"])
@pytest.mark.parametrize("save_unfull_chunk", [False, True])
@pytest.mark.parametrize("lmserver_v1_process", ["cpu"], indirect=True)
def test_paged_retrieve_prefix_hcu(
    chunk_size, backend, save_unfull_chunk, lmserver_v1_process, autorelease_v1
):
    """Run upstream prefix retrieval coverage with the HCU runtime patches active."""
    original_paged_retrieve_prefix(
        chunk_size, backend, save_unfull_chunk, lmserver_v1_process, autorelease_v1
    )
