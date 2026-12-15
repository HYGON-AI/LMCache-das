# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""HCU runtime entry point for the in-process LMCache connector."""

from __future__ import annotations

from typing import TYPE_CHECKING

import lmcache_hcu

if TYPE_CHECKING:
    import torch

lmcache_hcu.apply_runtime_patches()

from lmcache.integration.vllm.lmcache_connector_v1 import (
    LMCacheConnectorV1Dynamic,
)


class LMCacheHcuConnectorV1Dynamic(LMCacheConnectorV1Dynamic):
    """Upstream LMCache connector with HCU runtime patches."""

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        """Discover MLA cache groups before the adapter initializes storage."""
        from lmcache.v1.gpu_connector.gpu_connectors import (
            VLLMPagedMemGPUConnectorV3,
        )

        engine = self._lmcache_engine.lmcache_engine
        gpu = engine.gpu_connector if engine is not None else None
        # V3 normally discovers groups on first transfer. By then store()
        # has already allocated a MemoryObj using the legacy MLA width.
        # Preserve vLLM's layer order and let V3 discover shapes and dtypes.
        if (
            isinstance(gpu, VLLMPagedMemGPUConnectorV3)
            and gpu.use_mla
            and not gpu.init
            and kv_caches
        ):
            gpu.initialize_kvcaches_ptr(kvcaches=list(kv_caches.values()))
            gpu._initialize_kv_cache_pointers()

        super().register_kv_caches(kv_caches)
