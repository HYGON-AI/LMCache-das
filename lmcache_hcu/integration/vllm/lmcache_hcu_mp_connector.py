# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Explicit HCU entry point for both vLLM MP connector roles."""

import torch

import lmcache_hcu

# The upstream module binds cache-group helpers at import time.
lmcache_hcu.apply_vllm_patches()
if torch.version.hip is not None and not lmcache_hcu.LMCACHE_HCU_VLLM_PATCHED:
    raise RuntimeError("HCU MP runtime patches are not initialized")

from lmcache.integration.vllm.lmcache_mp_connector import (  # noqa: E402
    LMCacheMPConnector,
)


class LMCacheHcuMPConnector(LMCacheMPConnector):
    """Use the upstream MP connector with HCU runtime patches."""
