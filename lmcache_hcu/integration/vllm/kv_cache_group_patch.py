# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Runtime patches for vLLM KV cache group compatibility."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path


_installed = False


def install() -> None:
    """Install cache-group patches before the MP connector is imported."""

    global _installed

    if _installed:
        return

    edits_name = (
        "lmcache.integration.vllm.kv_cache_group_edits"
    )

    connector_name = (
        "lmcache.integration.vllm.lmcache_mp_connector"
    )

    connector = sys.modules.get(connector_name)

    if connector is not None and any(
        name in vars(connector)
        for name in (
            "apply_kv_cache_group_edits",
            "validate_kv_cache_groups",
            "create_engine_group_infos_from_vllm",
            "LMCacheMPWorkerAdapter",
            "LMCacheMPConnector",
        )
    ):
        raise RuntimeError(
            "Install HCU cache group patches before "
            "MP connector dependencies are bound"
        )

    if edits_name in sys.modules:
        raise RuntimeError(
            "KV cache group edits were imported before HCU patching"
        )

    parent = importlib.import_module(
        "lmcache.integration.vllm"
    )

    path = Path(__file__).with_name(
        "kv_cache_group_edits.py"
    )

    spec = importlib.util.spec_from_file_location(
        edits_name,
        path,
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"Cannot load HCU KV cache group edits: {path}"
        )

    module = importlib.util.module_from_spec(spec)

    sys.modules[edits_name] = module

    try:
        spec.loader.exec_module(module)

        upstream_groups = importlib.import_module(
            "lmcache.integration.vllm.kv_cache_groups"
        )

        from .kv_cache_groups import (
            create_engine_group_infos_from_vllm,
        )

    except BaseException:
        sys.modules.pop(edits_name, None)
        raise

    parent.kv_cache_group_edits = module

    upstream_groups.create_engine_group_infos_from_vllm = (
        create_engine_group_infos_from_vllm
    )

    _installed = True
