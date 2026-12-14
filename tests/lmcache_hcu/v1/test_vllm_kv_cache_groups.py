# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Reuse upstream vLLM cache-group conversion tests."""

from lmcache_tests.v1.test_vllm_kv_cache_groups import (
    test_conversion_defaults_to_single_group_without_config,
    test_conversion_preserves_engine_group_layers,
    test_conversion_splits_by_lmcache_layer_identity,
    test_conversion_resolves_sliding_window_size,
    test_conversion_ignores_full_attention_sliding_window,
    test_conversion_defaults_sliding_window_for_non_sw_spec,
    test_conversion_uniform_type_specs_resolve_per_layer,
    test_conversion_mixed_window_layers_in_one_group_rejected,
    test_conversion_mixed_kv_and_mla_groups,
    test_conversion_uniform_group_mixes_kv_and_mla_layouts,
    test_group_layers_by_identity_uses_per_layer_format,
    test_group_layers_by_identity_rejects_group_idx_length_mismatch,
)
