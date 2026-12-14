# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Reuse upstream LMCache functional tests."""

from lmcache_tests.v1.test_mem_kernels import (
    test_extract_and_load_back,
    test_lmcache_memcpy_async,
    test_lmcache_memcpy_async_int8_hidden132,
    test_multi_layer_kernel,
    test_multi_layer_kernel_hnd,
    test_multi_layer_kernel_use_mla,
    test_single_layer_kernel,
    test_single_layer_kernel_hnd,
)
