# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""HCU runtime entry point for the in-process LMCache connector."""

import lmcache_hcu

lmcache_hcu.apply_runtime_patches()

from lmcache.integration.vllm.lmcache_connector_v1 import (
    LMCacheConnectorV1Dynamic,
)


class LMCacheHcuConnectorV1Dynamic(LMCacheConnectorV1Dynamic):
    """Upstream LMCache connector with HCU runtime patches."""
