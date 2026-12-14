# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Runtime patches for HCU asymmetric KV format support."""

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum
from typing import Optional, TYPE_CHECKING
import sys

import torch

if TYPE_CHECKING:
    import lmcache.c_ops as lmc_ops
    from lmcache.v1.gpu_connector.kv_format.types import (
        DiscoverableKVCache,
    )

_installed = False


def _render_shape(fmt: "lmc_ops.EngineKVFormat", token: Callable[[str], str]) -> str:
    if fmt.name == "HCU_ASYMMETRIC":
        k = ", ".join(token(t) for t in ("NB", "NH", "BS", "HS"))
        v = ", ".join(token(t) for t in ("NB", "NH", "HS", "BS"))
        return f"{token('NL')} x (K:[{k}], V:[{v}])"

    *lists, inner = fmt.name.split("_X_")
    body = ", ".join(token(t) for t in inner.split("_"))
    return " x ".join([token(t) for t in lists] + [f"[{body}]"])


def resolve_block_stride_and_log_layout(
    kv_caches: DiscoverableKVCache,
    engine_kv_format: "lmc_ops.EngineKVFormat",
    layer_idx: int,
    group_idx: int,
) -> Optional[int]:
    """Resolve the per-block stride for a KV layer group and log its layout.

    Single entry point for :class:`KVLayerGroupsManager` to obtain the
    ``block_stride_elems`` value for :class:`PageBufferShapeDesc` and emit
    a one-shot layout audit line. All ``EngineKVFormat``-aware reasoning is
    kept here so callers never touch a "representative KV cache" tensor.

    * Block-axis formats (:data:`_BLOCK_AXIS_FORMATS`): ``stride(0)`` is
      the per-block step and is returned as-is. A value larger than the
      tight stride indicates dim-0 padding (e.g. DeepSeek V4 compressor
      caches sharing a KV pool with larger attn groups).
    * Other formats: dim-0 is not the block axis, so ``None`` is
      returned and ``shape_desc`` falls back to the tight stride. Any
      dim-0 padding in such formats is rejected with ``ValueError``
      since downstream kernels cannot honour it.

    Args:
        kv_caches: Full KV cache structure (already normalised).
        engine_kv_format: Format of ``kv_caches``.
        layer_idx: 0-based layer index used as the layout probe.
        group_idx: 0-based group index, used only for logging.

    Returns:
        ``stride(0)`` for block-axis formats; ``None`` otherwise.

    Raises:
        ValueError: Non-block-axis format carries dim-0 padding.
    """

    import lmcache.c_ops as lmc_ops
    from lmcache.v1.gpu_connector import utils

    _BLOCK_AXIS_FORMATS = utils._BLOCK_AXIS_FORMATS
    logger = utils.logger

    def _pick_layout_probe_tensor() -> torch.Tensor:
        # Layout probe only (shape/stride/storage_offset/dtype); not
        # the K/V slice fed to the transfer kernel.
        # - Cross-layer formats: ``kv_caches`` is the single backing
        #   tensor packing all layers along dim-1; indexing dim-0
        #   (= NB) would yield a per-block slice, so return the whole
        #   tensor (its ``stride(0)`` is the authoritative per-NB step).
        # - SGL MHA: outer list is K/V (length 2), inner list is
        #   per-layer; K & V share shape/stride by construction.
        # - Other formats: ``kv_caches`` is already a per-layer list.
        if engine_kv_format.name == "HCU_ASYMMETRIC":
            return kv_caches[layer_idx][0]

        if lmc_ops.is_cross_layer(engine_kv_format):
            if not isinstance(kv_caches, torch.Tensor):
                raise TypeError(
                    "Cross-layer EngineKVFormat expects a single backing "
                    f"torch.Tensor, got {type(kv_caches).__name__}."
                )
            return kv_caches
        if lmc_ops.is_kv_list(engine_kv_format):
            return kv_caches[0][layer_idx]  # type: ignore[index,return-value]
        return kv_caches[layer_idx]  # type: ignore[index,return-value]

    rep = _pick_layout_probe_tensor()

    block_stride_elems: Optional[int]
    if engine_kv_format in _BLOCK_AXIS_FORMATS and rep.ndim > 0:
        block_stride_elems = int(rep.stride(0))
    else:
        # Non-block-axis format: detect forbidden dim-0 padding.
        if rep.ndim >= 2:
            tight_dim0 = 1
            for d in range(1, rep.ndim):
                tight_dim0 *= int(rep.shape[d])
            padding = int(rep.stride(0)) - tight_dim0
            if padding > 0:
                raise ValueError(
                    "resolve_block_stride_and_log_layout: group's probe "
                    f"tensor has dim-0 padding ({padding} elements per "
                    f"block) but engine_kv_format={engine_kv_format!r} is not "
                    "a supported dim-0-padded format (only "
                    "NL_X_NB_BS_HS is); downstream transfer kernels "
                    "cannot honour this padding and would read/write "
                    "wrong bytes. "
                    f"layer_idx={layer_idx}, shape={tuple(rep.shape)}, "
                    f"stride={tuple(rep.stride())}, "
                    f"tight_stride0={tight_dim0}, "
                    f"storage_offset={int(rep.storage_offset())}, "
                    f"dtype={rep.dtype}."
                )
        block_stride_elems = None

    # Best-effort layout audit log; the log line itself must not raise.
    shape = tuple(rep.shape)
    stride = tuple(rep.stride())
    try:
        inner = 1
        for s in shape[1:]:
            inner *= int(s)
        padding_per_block = stride[0] - inner if stride else 0
    except Exception:
        padding_per_block = -1
    try:
        storage_nbytes = rep.untyped_storage().nbytes()
    except Exception:
        storage_nbytes = -1
    logger.info(
        "Group %d first-layer tensor: layer_idx=%d shape=%s "
        "stride=%s is_contiguous=%s dtype=%s device=%s "
        "storage_offset=%d numel=%d storage_nbytes=%d "
        "padding_per_block=%d",
        group_idx,
        layer_idx,
        shape,
        stride,
        rep.is_contiguous(),
        rep.dtype,
        rep.device,
        rep.storage_offset(),
        rep.numel(),
        storage_nbytes,
        padding_per_block,
    )

    return block_stride_elems


def _patch_python_fallback() -> None:
    from lmcache import python_ops_fallback as fallback

    original_enum = fallback.EngineKVFormat

    if hasattr(original_enum, "HCU_ASYMMETRIC"):
        return

    members = {
        name: int(value)
        for name, value in original_enum.__members__.items()
    }

    members["HCU_ASYMMETRIC"] = 11

    extended_enum = IntEnum(
        "EngineKVFormat",
        members,
        module=fallback.__name__,
    )

    original_is_layer_list = fallback.is_layer_list

    def is_layer_list(engine_kv_format):
        return (
            int(engine_kv_format) == 11
            or original_is_layer_list(engine_kv_format)
        )

    fallback.EngineKVFormat = extended_enum
    fallback.GPUKVFormat = extended_enum
    fallback.is_layer_list = is_layer_list


def _patch_layout_hints() -> None:
    from lmcache.v1.gpu_connector.kv_format.types import LayoutHints

    LayoutHints.__annotations__["hcu_asymmetric_num_layers"] = int
    LayoutHints.__optional_keys__ = (
        LayoutHints.__optional_keys__ | {"hcu_asymmetric_num_layers"}
    )


def install() -> None:
    """Install HCU layout support before cache objects are created."""

    global _installed

    if _installed:
        return

    from lmcache_hcu import c_ops

    lmc_ops = c_ops.install()

    _patch_layout_hints()

    from lmcache.v1.gpu_connector import utils
    from lmcache.v1.gpu_connector.kv_format.specs import (
        base,
        registry,
    )

    from lmcache_hcu.v1.gpu_connector.kv_format.specs.hcu_asymmetric import (
        HCUAsymmetricSpec,
    )

    enum_type = lmc_ops.EngineKVFormat

    # The registry must use the same enum type as the HCU kernels.
    if any(
        type(fmt) is not enum_type
        or type(cls.engine_kv_format) is not enum_type
        for fmt, cls in registry.SPECS.items()
    ):
        raise RuntimeError(
            "KV format registry was initialized before HCU c_ops"
        )

    if any(
        type(fmt) is not enum_type
        for fmt in utils._BLOCK_AXIS_FORMATS
    ):
        raise RuntimeError(
            "KV format utilities were initialized before HCU c_ops"
        )

    fmt = enum_type.HCU_ASYMMETRIC

    previous_stride = utils.resolve_block_stride_and_log_layout

    _patch_python_fallback()

    registry.SPECS[fmt] = HCUAsymmetricSpec

    base._render_shape = _render_shape

    utils.resolve_block_stride_and_log_layout = (
        resolve_block_stride_and_log_layout
    )

    # Update a direct function reference if the module is already loaded.
    groups = sys.modules.get("lmcache.v1.kv_layer_groups")

    if groups is not None and getattr(
        groups,
        "resolve_block_stride_and_log_layout",
        None,
    ) is previous_stride:
        groups.resolve_block_stride_and_log_layout = (
            resolve_block_stride_and_log_layout
        )

    _installed = True
