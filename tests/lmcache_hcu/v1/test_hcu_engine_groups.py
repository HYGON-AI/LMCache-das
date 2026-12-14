# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tests for HCU asymmetric engine-group registration."""

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.kv_cache_interface import FullAttentionSpec

from lmcache.integration.vllm.kv_cache_groups import (
    create_engine_group_infos_from_vllm,
)


def make_caches(dtype):
    return {
        f"layer{i}": [
            torch.empty(
                (8, 4, 64, 128),
                dtype=dtype,
                device="cuda",
            ),
            torch.empty(
                (8, 4, 128, 64),
                dtype=dtype,
                device="cuda",
            ),
        ]
        for i in range(2)
    }


def make_config(caches, dtype, block_size=64):
    spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=4,
        head_size=128,
        dtype=dtype,
    )

    return SimpleNamespace(
        num_blocks=8,
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=list(caches),
                kv_cache_spec=spec,
            ),
        ],
    )


@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16, torch.float16],
)
def test_hcu_engine_group(dtype, monkeypatch):
    monkeypatch.setenv(
        "VLLM_HCU_USE_CUSTOM_FLASH_ATTN", "1"
    )

    caches = make_caches(dtype)
    config = make_config(caches, dtype)

    groups = create_engine_group_infos_from_vllm(
        config,
        caches,
    )

    assert len(groups) == 1

    group = groups[0]

    assert group.engine_group_id == 0
    assert tuple(group.layer_indices) == (0, 1)
    assert group.tokens_per_block == 64
    assert group.sw_size_tokens == -1


@pytest.mark.parametrize(
    "case, message",
    [
        ("disabled", "requires HCU custom flash attention"),
        ("multiple_groups", "exactly one engine group"),
        ("block_size", "geometry does not match"),
        ("num_blocks", "block count does not match"),
        ("incomplete_group", "cover all registered layers"),
    ],
)
def test_hcu_engine_group_rejects_invalid_config(
    case,
    message,
    monkeypatch,
):
    monkeypatch.setenv(
        "VLLM_HCU_USE_CUSTOM_FLASH_ATTN", "1"
    )

    dtype = torch.bfloat16

    caches = make_caches(dtype)
    config = make_config(caches, dtype)

    if case == "disabled":
        monkeypatch.setenv(
            "VLLM_HCU_USE_CUSTOM_FLASH_ATTN", "0"
        )

    elif case == "multiple_groups":
        config.kv_cache_groups.append(
            config.kv_cache_groups[0]
        )

    elif case == "block_size":
        config = make_config(
            caches,
            dtype,
            block_size=128,
        )

    elif case == "num_blocks":
        config.num_blocks = 16

    elif case == "incomplete_group":
        config.kv_cache_groups[0].layer_names = [
            "layer0"
        ]

    with pytest.raises(ValueError, match=message):
        create_engine_group_infos_from_vllm(
            config,
            caches,
        )


def test_vllm_spec_kind_compatibility():
    from lmcache.integration.vllm.kv_cache_group_edits import (
        KVCacheSpecKind,
        get_kv_cache_spec_kind,
    )

    spec = FullAttentionSpec(
        block_size=64,
        num_kv_heads=4,
        head_size=128,
        dtype=torch.bfloat16,
    )

    assert (
        get_kv_cache_spec_kind(spec)
        == KVCacheSpecKind.FULL_ATTENTION
    )
