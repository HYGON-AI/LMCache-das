# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Reuse upstream GPU connector functional tests."""

from lmcache_tests.v1.test_gpu_connector import (
    test_vllm_paged_connector_v2_with_gpu_and_mla,
    test_vllm_paged_connector_v3_with_gpu_and_mla,
    test_layerwise_vllm_paged_connector_with_gpu,
    test_batched_layerwise_vllm_paged_connector_with_gpu,
    test_layerwise_vllm_buffer_connector_with_gpu,
    test_sglang_connector_with_gpu_and_mla,
)
