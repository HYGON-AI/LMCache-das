# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tests for HCU Classic Attention subpaged KV views."""

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.kv_cache_interface import FullAttentionSpec

from lmcache.integration.vllm.kv_cache_group_edits import (
    apply_kv_cache_group_edits,
)


def make_config(block_size=64, head_size=8, has_mamba=True):
    spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=head_size,
        dtype=torch.bfloat16,
    )

    return SimpleNamespace(
        has_mamba_layers=has_mamba,
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=["layer0"],
                kv_cache_spec=spec,
            )
        ],
    )


@pytest.mark.parametrize(
    "layout",
    ["kv_first", "transposed_block_first"],
)
def test_hcu_subpaged_zero_copy(layout):
    raw = torch.arange(
        2 * 12 * 16 * 2 * 8,
        dtype=torch.float32,
    ).to(torch.bfloat16)

    if layout == "kv_first":
        cache = raw.view(2, 12, 16, 2, 8)
        expected = cache.view(2, 3, 64, 2, 8)
    else:
        block_first = raw.view(12, 2, 16, 2, 8)
        cache = block_first.transpose(0, 1)
        expected = block_first.view(3, 2, 64, 1, 16)

    result = apply_kv_cache_group_edits(
        make_config(),
        {"layer0": cache},
    )["layer0"]

    assert result.shape == expected.shape
    assert torch.equal(result, expected)

    assert result.data_ptr() == cache.data_ptr()

    assert (
        result.untyped_storage().data_ptr()
        == cache.untyped_storage().data_ptr()
    )

    # Writes through the edited view must reach the engine cache.
    result.flatten()[0] = -7

    assert cache[0, 0, 0, 0, 0].item() == -7


@pytest.mark.parametrize(
    "case, message",
    [
        ("block_size", "must be a multiple"),
        ("page_count", "page count is not aligned"),
        ("page_bytes", "logical page bytes mismatch"),
        ("stride", "Unsupported HCU subpaged attention stride"),
    ],
)
def test_hcu_subpaged_rejects_invalid_view(case, message):
    cache = torch.zeros(
        (2, 12, 16, 2, 8),
        dtype=torch.bfloat16,
    )

    config = make_config()

    if case == "block_size":
        config = make_config(block_size=60)

    elif case == "page_count":
        cache = torch.zeros(
            (2, 10, 16, 2, 8),
            dtype=torch.bfloat16,
        )

    elif case == "page_bytes":
        config = make_config(head_size=16)

    elif case == "stride":
        cache = torch.zeros(
            (2, 12, 16, 2, 16),
            dtype=torch.bfloat16,
        )[..., ::2]

    with pytest.raises(ValueError, match=message):
        apply_kv_cache_group_edits(
            config,
            {"layer0": cache},
        )


@pytest.mark.parametrize("has_mamba", [True, False])
def test_matching_block_size_remains_unchanged(has_mamba):
    cache = torch.empty(
        (2, 3, 64, 2, 8),
        dtype=torch.bfloat16,
    )

    result = apply_kv_cache_group_edits(
        make_config(has_mamba=has_mamba),
        {"layer0": cache},
    )

    assert result["layer0"] is cache
