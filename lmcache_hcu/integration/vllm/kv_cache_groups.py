# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""HCU asymmetric engine-group adaptation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from lmcache.v1.gpu_connector.kv_format.types import LayoutHints

from lmcache.integration.vllm.kv_cache_groups import (
    EngineGroupInfo,
    _merge_layer_sw_sizes,
    _resolve_per_layer_sw_sizes,
    logger,
)


def create_engine_group_infos_from_vllm(
    kv_cache_config: Any,
    kv_caches: Mapping[str, Any],
    layout_hints: "LayoutHints | None" = None,
) -> list[EngineGroupInfo]:
    """Build the LMCache engine group infos from vLLM metadata and registered tensors.

    This is the single entry point for the vLLM -> LMCache conversion. It reads
    the vLLM-specific fields (``KVCacheConfig.kv_cache_groups`` and
    ``KVCacheGroupSpec.layer_names`` from the v1 KV cache interface), maps each
    engine KV cache group's layer names to registered tensor indices, then
    splits the layers by physical transfer identity using the real tensors (via
    the shared :func:`lmcache.v1.kv_layer_groups.group_layers_by_identity`).
    vLLM-specific field access is intentionally confined to this function.

    Args:
        kv_cache_config: vLLM ``KVCacheConfig`` describing the engine KV cache
            groups (or ``None`` / no groups, which yields a single-group spec).
        kv_caches: Registered KV tensors keyed by layer name, in registration
            order. Keys provide the layer-name -> tensor-index mapping; values
            are inspected for physical shape and dtype.
        layout_hints: Optional engine-provided layout hints forwarded to format
            detection (e.g. ``NHD``/``HND`` and compression metadata).

    Returns:
        The list of ``EngineGroupInfo`` in protocol order, i.e. the LMCache group
        order used by store/retrieve block IDs.
    """
    # First Party
    from lmcache.utils import EngineType
    from lmcache.v1.gpu_connector.utils import (
        normalize_and_discover_per_layer_formats,
    )
    from lmcache.v1.kv_layer_groups import (
        EXCLUDED_ENGINE_GROUP,
        group_layers_by_identity,
    )

    # vLLM-specific field access (confined to this function): map each
    # registered KV tensor to its vLLM engine KV cache group index. vLLM places
    # every registered layer in exactly one group; layers in different groups
    # have disjoint block-id spaces and must not share an LMCache group. ``None``
    # means a single (non-hybrid) group, i.e. every layer shares one block-id
    # space.
    per_layer_discoverable_kv_caches = list(kv_caches.values())
    layer_to_idx = {name: idx for idx, name in enumerate(kv_caches.keys())}
    vllm_groups = (
        getattr(kv_cache_config, "kv_cache_groups", ()) or ()
        if kv_cache_config is not None
        else ()
    )

    layer_index_groups = [
        [layer_to_idx[name] for name in group.layer_names] for group in vllm_groups
    ]
    # HCU asymmetric KV caches use separate K/V tensors.
    # Support homogeneous, single-group full attention without
    # passing the asymmetric pairs to the generic format detector.
    if any(
        isinstance(cache, (tuple, list))
        for cache in per_layer_discoverable_kv_caches
    ):
        import os

        import torch

        from lmcache_hcu.v1.gpu_connector.kv_format.hcu_asymmetric import (
            validate_hcu_kv_pairs,
        )

        if (
            torch.version.hip is None
            or os.environ.get(
                "VLLM_HCU_USE_CUSTOM_FLASH_ATTN", "False"
            ).lower() not in ("true", "1")
        ):
            raise ValueError(
                "Separate K/V registration requires HCU custom flash attention"
            )

        validate_hcu_kv_pairs(per_layer_discoverable_kv_caches)

        if len(vllm_groups) != 1:
            raise ValueError(
                "HCU asymmetric KV requires exactly one engine group"
            )

        group = vllm_groups[0]
        spec = group.kv_cache_spec

        if (
            type(spec).__name__ != "FullAttentionSpec"
            or getattr(spec, "sliding_window", None) is not None
            or getattr(spec, "attention_chunk_size", None) is not None
        ):
            raise ValueError(
                "HCU asymmetric KV requires non-hybrid full attention"
            )

        if (
            len(group.layer_names) != len(kv_caches)
            or set(group.layer_names) != set(kv_caches)
        ):
            raise ValueError(
                "HCU asymmetric engine group must cover all registered layers"
            )

        key = per_layer_discoverable_kv_caches[0][0]
        nb, nh, bs, hs = key.shape

        if key.device.type != "cuda":
            raise ValueError("Expected HCU GPU KV tensors")

        if (
            spec.block_size != bs
            or spec.num_kv_heads != nh
            or spec.head_size != hs
            or spec.dtype != key.dtype
        ):
            raise ValueError(
                "HCU asymmetric KV geometry does not match engine spec"
            )

        if getattr(kv_cache_config, "num_blocks", nb) != nb:
            raise ValueError(
                "HCU asymmetric KV block count does not match engine config"
            )

        logger.debug(
            "HCU asymmetric engine group: "
            "layers=%d, blocks=%d, block_size=%d, "
            "num_heads=%d, head_size=%d, dtype=%s",
            len(kv_caches),
            nb,
            bs,
            nh,
            hs,
            key.dtype,
        )

        return [
            EngineGroupInfo(
                engine_group_id=0,
                layer_indices=tuple(range(len(kv_caches))),
                tokens_per_block=bs,
                sw_size_tokens=-1,
            )
        ]

    normalized_kv_caches, engine_kv_formats = normalize_and_discover_per_layer_formats(
        per_layer_discoverable_kv_caches,
        layer_index_groups,
        EngineType.VLLM,
        layout_hints,
    )
    num_layers = len(engine_kv_formats)
    # Layers absent from every engine group's ``layer_names`` are cross-layer
    # KV-sharing layers (e.g. google/gemma-4-E4B-it): vLLM aliases them to a
    # target owner's KV tensor, so the owner's group already covers them. Tag
    # them EXCLUDED_ENGINE_GROUP so they form no group of their own (a
    # wrong-block-size group would corrupt the per-group block-id counts).
    per_layer_group_idx: list[int] | None = None
    group_tokens_per_block: dict[int, int] = {}
    per_layer_sw_size = [-1] * num_layers
    if vllm_groups:
        per_layer_group_idx = [EXCLUDED_ENGINE_GROUP] * num_layers
        for engine_group_id, group in enumerate(vllm_groups):
            # The spec's block_size is the logical tokens covered by one of
            # this group's paged chunks (block IDs); the physical slot count
            # per chunk is discovered later from the registered tensors.
            group_tokens_per_block[engine_group_id] = group.kv_cache_spec.block_size
            for name in group.layer_names:
                per_layer_group_idx[layer_to_idx[name]] = engine_group_id
        per_layer_sw_size = _resolve_per_layer_sw_sizes(
            vllm_groups, layer_to_idx, num_layers
        )

    # Within one vLLM engine group, layers can have different hidden dimensions
    # (e.g. a different head count), which require different GPU copy kernels.
    # ``group_layers_by_identity`` splits each engine group further by physical
    # transfer identity (kv_size, num_heads, head_size, block_size, dtype), so
    # every resulting LMCache group can be served by a single copy kernel. It is
    # the shared, engine-neutral primitive the server reuses to reproduce the
    # same grouping from the registered tensors.
    return [
        EngineGroupInfo(
            engine_group_id=identity.engine_group_idx,
            layer_indices=tuple(indices),
            tokens_per_block=group_tokens_per_block.get(identity.engine_group_idx, 0),
            sw_size_tokens=_merge_layer_sw_sizes(per_layer_sw_size, indices),
        )
        for identity, indices in group_layers_by_identity(
            normalized_kv_caches,
            engine_kv_formats,
            per_layer_group_idx,
        )
    ]
