# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Reuse upstream KV format geometry tests with HCU patches."""

from lmcache_tests.v1.gpu_connector.test_kv_format_specs import (
    case,
    test_static_metadata,
    test_scalar_geometry,
    test_num_blocks_and_block_size,
    test_data_ptrs_shape,
    test_all_extension_formats_registered,
    test_spec_carries_attention_backends,
    test_facade_diagnostic_labels,
)
