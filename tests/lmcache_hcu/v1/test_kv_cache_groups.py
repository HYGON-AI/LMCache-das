# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Reuse upstream engine-group protocol tests."""

from lmcache_tests.v1.test_kv_cache_groups import (
    test_engine_group_infos_default_to_one_engine_group,
    test_engine_group_infos_build_per_layer_engine_group_indices,
    test_engine_group_infos_expand_engine_block_ids,
    test_engine_group_info_old_payload_defaults_sw_size,
    test_engine_group_infos_msgspec_round_trip,
    test_engine_group_infos_exclude_uncovered_layers,
    test_engine_group_infos_reject_out_of_range_layer,
    test_slice_block_ids_uniform_block_sizes,
    test_slice_block_ids_heterogeneous_block_sizes,
    test_slice_block_ids_smaller_than_base_block_sizes,
    test_slice_block_ids_nonzero_start_offset,
    test_slice_block_ids_missing_group_yields_empty,
    test_slice_block_ids_misaligned_range_raises,
)
