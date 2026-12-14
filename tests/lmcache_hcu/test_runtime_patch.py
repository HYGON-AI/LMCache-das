# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tests for LMCache-HCU runtime patch activation."""

from pathlib import Path

import pytest
import torch

import lmcache_hcu


def test_common_runtime_activation():
    if (
        torch.version.hip is None
        or not torch.cuda.is_available()
    ):
        pytest.skip("HCU GPU required")

    import lmcache.c_ops as ops

    from lmcache.v1.gpu_connector.gpu_connectors import (
        VLLMPagedMemGPUConnectorV2,
    )

    from lmcache.v1.gpu_connector.kv_format.specs import (
        registry,
    )

    from lmcache.v1.platform.cuda.cache_context import (
        GPUCacheContext,
        PlainGPUCacheContext,
    )

    from lmcache_hcu.v1.gpu_connector import (
        gpu_connector_patch,
    )

    from lmcache_hcu.v1.gpu_connector.kv_format import (
        layout_patch,
    )

    from lmcache_hcu.v1.gpu_connector.kv_format.specs.hcu_asymmetric import (
        HCUAsymmetricSpec,
    )

    from lmcache_hcu.v1.platform.cuda import (
        cache_context_patch,
    )

    assert lmcache_hcu.LMCACHE_HCU_PATCHED

    assert layout_patch._installed
    assert gpu_connector_patch._installed
    assert cache_context_patch._installed

    fmt = ops.EngineKVFormat.HCU_ASYMMETRIC

    assert registry.get_spec_class(fmt) is HCUAsymmetricSpec

    assert GPUCacheContext.__init__ is (
        cache_context_patch._gpu_cache_context_init
    )

    assert PlainGPUCacheContext.__init__ is (
        cache_context_patch._plain_gpu_cache_context_init
    )

    assert VLLMPagedMemGPUConnectorV2._transfer_kv is (
        gpu_connector_patch
        .VLLMPagedMemGPUConnectorV2
        ._transfer_kv
    )

    before = (
        VLLMPagedMemGPUConnectorV2.__init__,
        GPUCacheContext.__init__,
        PlainGPUCacheContext.__init__,
    )

    lmcache_hcu.apply_runtime_patches()

    after = (
        VLLMPagedMemGPUConnectorV2.__init__,
        GPUCacheContext.__init__,
        PlainGPUCacheContext.__init__,
    )

    assert before == after


def test_vllm_runtime_activation():
    if torch.version.hip is None:
        pytest.skip("HCU environment required")

    pytest.importorskip("vllm")

    lmcache_hcu.apply_vllm_patches()

    from lmcache.integration.vllm import (
        kv_cache_group_edits,
        kv_cache_groups,
        vllm_multi_process_adapter,
    )

    from lmcache_hcu.integration.vllm import (
        kv_cache_group_patch,
        mp_worker_adapter_patch,
    )

    assert lmcache_hcu.LMCACHE_HCU_VLLM_PATCHED

    assert kv_cache_group_patch._installed
    assert mp_worker_adapter_patch._installed

    expected = (
        Path(kv_cache_group_patch.__file__)
        .with_name("kv_cache_group_edits.py")
        .resolve()
    )

    assert Path(
        kv_cache_group_edits.__file__
    ).resolve() == expected

    cls = vllm_multi_process_adapter.LMCacheMPWorkerAdapter

    assert cls._send_register_kv_caches_request is (
        mp_worker_adapter_patch._send_register_kv_caches_request
    )

    patched = (
        kv_cache_groups.create_engine_group_infos_from_vllm,
        cls._send_register_kv_caches_request,
    )

    lmcache_hcu.apply_vllm_patches()

    assert patched == (
        kv_cache_groups.create_engine_group_infos_from_vllm,
        cls._send_register_kv_caches_request,
    )


def test_mp_layout_hints_roundtrip():
    from lmcache.v1.gpu_connector.kv_format.types import LayoutHints
    from lmcache.v1.multiprocess.protocol import (
        RequestType,
        get_payload_classes,
    )
    from lmcache.v1.multiprocess.mq import (
        msgspec_encode,
        msgspec_decode,
    )

    assert LayoutHints in get_payload_classes(
        RequestType.REGISTER_KV_CACHE
    )

    assert LayoutHints.__annotations__["hcu_asymmetric_num_layers"] is int
    assert "hcu_asymmetric_num_layers" in LayoutHints.__optional_keys__

    for hints in (
        {"hcu_asymmetric_num_layers": 36},
        {"kv_layout": "NHD"},
        {"kv_layout": "HND"},
        {},
    ):
        encoded = msgspec_encode(hints, cls=LayoutHints)
        decoded = msgspec_decode(encoded, cls=LayoutHints)

        assert decoded == hints
