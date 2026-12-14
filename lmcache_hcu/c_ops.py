# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Runtime native operator overrides for LMCache v0.5.1."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any


_MEM_KERNEL_OVERRIDES = (
    "multi_layer_kv_transfer",
    "multi_layer_kv_transfer_asymmetric",
    "multi_layer_kv_transfer_unilateral",
    "single_layer_kv_transfer",
    "single_layer_kv_transfer_sgl",
    "load_and_reshape_flash",
    "reshape_and_cache_back_flash",
    "lmcache_memcpy_async",
)

_MP_KERNEL_OVERRIDES = (
    "multi_layer_block_kv_transfer",
    "execute_object_group_transfer",
)

_FORMAT_OVERRIDES = (
    "is_cross_layer",
    "is_kv_list",
    "is_layer_list",
    "is_mla",
)

_TYPE_OVERRIDES = (
    "TransferDirection",
    "EngineKVFormat",
    "GPUKVFormat",
    "PageBufferShapeDesc",
    "StagingCopy",
    "LaunchVar",
    "BatchStep",
    "KernelGroupSpec",
)

HCU_OVERRIDES = (
    _MEM_KERNEL_OVERRIDES
    + _MP_KERNEL_OVERRIDES
    + _FORMAT_OVERRIDES
    + _TYPE_OVERRIDES
)

_base_c_ops: ModuleType | None = None


def install() -> ModuleType:
    """Install HCU native overrides into the LMCache backend."""

    global _base_c_ops

    import torch
    import lmcache

    if torch.version.hip is None:
        raise RuntimeError(
            "LMCache-HCU requires HIP-enabled PyTorch"
        )

    base = importlib.import_module("lmcache.c_ops")

    if _base_c_ops is not None:
        if base is not _base_c_ops:
            raise RuntimeError(
                "LMCache native backend changed after patching"
            )
        return _base_c_ops

    if not str(getattr(base, "__file__", "")).endswith(".so"):
        raise RuntimeError(
            "LMCache native backend is unavailable"
        )

    hcu = importlib.import_module(
        "lmcache_hcu.hcu_c_ops"
    )

    # Resolve all required symbols before changing the backend.
    overrides = {
        name: getattr(hcu, name)
        for name in HCU_OVERRIDES
    }

    if hcu.GPUKVFormat is not hcu.EngineKVFormat:
        raise RuntimeError(
            "Inconsistent HCU KV format aliases"
        )

    # Preserve the upstream merged module and its other operators.
    base.__dict__.update(overrides)

    lmcache.c_ops = base
    _base_c_ops = base

    return base


def __getattr__(name: str) -> Any:
    if _base_c_ops is None:
        raise AttributeError(
            f"HCU native overrides are not installed: {name}"
        )

    return getattr(_base_c_ops, name)


def __dir__() -> list[str]:
    names = set(globals())

    if _base_c_ops is not None:
        names.update(dir(_base_c_ops))

    return sorted(names)
