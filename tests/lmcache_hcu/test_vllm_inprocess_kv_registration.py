# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for in-process KV cache registration on HCU."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lmcache.integration.vllm.vllm_v1_adapter import LMCacheConnectorV1Impl
from lmcache.v1.gpu_connector.gpu_connectors import VLLMPagedMemGPUConnectorV3
from lmcache.v1.metadata import LMCacheMetadata
from lmcache_hcu.integration.vllm.lmcache_hcu_connector_v1 import (
    LMCacheHcuConnectorV1Dynamic,
)


def _make_connector(gpu_connector, post_init):
    # Exercise both registration methods without starting a vLLM server.
    adapter = object.__new__(LMCacheConnectorV1Impl)
    adapter.kv_caches = {}
    adapter._manager = SimpleNamespace(
        lmcache_engine=SimpleNamespace(gpu_connector=gpu_connector),
        post_init=post_init,
    )
    connector = object.__new__(LMCacheHcuConnectorV1Dynamic)
    connector._lmcache_engine = adapter
    return connector


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires an HCU")
@pytest.mark.parametrize("use_gpu", [False, True])
def test_mla_groups_ready_at_post_init(use_gpu):
    device = torch.device("cuda", torch.cuda.current_device())
    metadata = LMCacheMetadata(
        model_name="test_mla",
        world_size=1,
        local_world_size=1,
        worker_id=0,
        local_worker_id=0,
        kv_dtype=torch.uint8,
        kv_shape=(1, 1, 256, 1, 576),
        use_mla=True,
        chunk_size=256,
    )
    gpu = VLLMPagedMemGPUConnectorV3(metadata, device, use_gpu=use_gpu)
    caches = {
        "indexer": torch.empty((8, 64, 128), dtype=torch.bfloat16, device=device),
        "attention": torch.empty((8, 64, 656), dtype=torch.uint8, device=device),
    }

    def check_groups():
        assert gpu.init
        assert metadata.get_shapes(256) == [
            torch.Size([1, 1, 256, 128]),
            torch.Size([1, 1, 256, 656]),
        ]
        assert metadata.get_dtypes() == [torch.bfloat16, torch.uint8]

    post_init = Mock(side_effect=check_groups)
    connector = _make_connector(gpu, post_init)
    connector.register_kv_caches(caches)
    post_init.assert_called_once_with()


@pytest.mark.parametrize("use_mla, initialized", [(False, False), (True, True)])
def test_skip_eager_initialization(use_mla, initialized):
    gpu = Mock(spec=VLLMPagedMemGPUConnectorV3, use_mla=use_mla, init=initialized)
    post_init = Mock()
    connector = _make_connector(gpu, post_init)
    caches = {"attention": torch.empty(1)}
    connector.register_kv_caches(caches)
    assert connector._lmcache_engine.kv_caches is caches
    post_init.assert_called_once_with()
    gpu.initialize_kvcaches_ptr.assert_not_called()
    gpu._initialize_kv_cache_pointers.assert_not_called()
