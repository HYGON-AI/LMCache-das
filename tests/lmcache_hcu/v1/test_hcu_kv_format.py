# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tests for HCU asymmetric KV cache geometry."""

import pytest
import torch

from lmcache_hcu.v1.gpu_connector.kv_format.hcu_asymmetric import (
    validate_hcu_kv_pairs,
    flatten_hcu_kv_pairs,
    restore_hcu_kv_pairs,
)


def make_pairs(dtype=torch.bfloat16, num_layers=3):
    return [
        [
            torch.empty((8, 4, 64, 128), dtype=dtype),
            torch.empty((8, 4, 128, 64), dtype=dtype),
        ]
        for _ in range(num_layers)
    ]


@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16, torch.float16],
)
def test_hcu_kv_pairs_roundtrip(dtype):
    pairs = make_pairs(dtype)

    validate_hcu_kv_pairs(pairs)

    flat = flatten_hcu_kv_pairs(pairs)

    assert len(flat) == 6

    for i, (key, value) in enumerate(pairs):
        assert flat[2 * i] is key
        assert flat[2 * i + 1] is value

    restored = restore_hcu_kv_pairs(flat, 3)

    for original, recovered in zip(pairs, restored):
        assert recovered[0] is original[0]
        assert recovered[1] is original[1]


@pytest.mark.parametrize(
    "case",
    [
        "empty",
        "invalid_pair",
        "invalid_value_shape",
        "unsupported_dtype",
        "dtype_mismatch",
        "non_contiguous",
        "geometry_mismatch",
        "ambiguous_layout",
    ],
)
def test_invalid_hcu_kv_pairs(case):
    pairs = make_pairs()

    if case == "empty":
        pairs = []

    elif case == "invalid_pair":
        pairs[0] = [pairs[0][0]]

    elif case == "invalid_value_shape":
        pairs[0][1] = torch.empty_like(pairs[0][0])

    elif case == "unsupported_dtype":
        pairs = make_pairs(torch.float32)

    elif case == "dtype_mismatch":
        pairs[0][1] = pairs[0][1].to(torch.float16)

    elif case == "non_contiguous":
        pairs[0][1] = pairs[0][0].transpose(-1, -2)

    elif case == "geometry_mismatch":
        pairs[1] = [
            torch.empty((9, 4, 64, 128), dtype=torch.bfloat16),
            torch.empty((9, 4, 128, 64), dtype=torch.bfloat16),
        ]

    elif case == "ambiguous_layout":
        pairs[0] = [
            torch.empty((8, 4, 64, 64), dtype=torch.bfloat16),
            torch.empty((8, 4, 64, 64), dtype=torch.bfloat16),
        ]

    with pytest.raises(ValueError):
        validate_hcu_kv_pairs(pairs)


def test_restore_hcu_kv_pairs_rejects_invalid_count():
    flat = flatten_hcu_kv_pairs(make_pairs())

    with pytest.raises(ValueError):
        restore_hcu_kv_pairs(flat, 2)


@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16, torch.float16],
)
def test_hcu_asymmetric_spec(dtype):
    import lmcache.c_ops as lmc_ops

    from lmcache_hcu.v1.gpu_connector.kv_format.specs.hcu_asymmetric import (
        HCUAsymmetricSpec,
    )

    pairs = make_pairs(dtype)

    spec = HCUAsymmetricSpec(pairs)

    assert (
        spec.engine_kv_format
        == lmc_ops.EngineKVFormat.HCU_ASYMMETRIC
    )

    assert spec.num_layers() == 3
    assert spec.num_blocks() == 8
    assert spec.block_size() == 64
    assert spec.num_heads() == 4
    assert spec.head_size() == 128
    assert spec.hidden_dim() == 512
    assert spec.page_buffer_size() == 512
    assert spec.tokens_per_layer() == 512
    assert spec.elements_per_layer() == 524288
    assert spec.dtype() == dtype

    # MP kernels require all K pointers followed by all V pointers.
    assert spec.data_ptrs([0, 1, 2]) == [
        pairs[0][0].data_ptr(),
        pairs[1][0].data_ptr(),
        pairs[2][0].data_ptr(),
        pairs[0][1].data_ptr(),
        pairs[1][1].data_ptr(),
        pairs[2][1].data_ptr(),
    ]

    # Also verify a non-sequential subset of layers.
    assert spec.data_ptrs([2, 0]) == [
        pairs[2][0].data_ptr(),
        pairs[0][0].data_ptr(),
        pairs[2][1].data_ptr(),
        pairs[0][1].data_ptr(),
    ]


def test_hcu_layout_registry():
    import lmcache.c_ops as lmc_ops

    from lmcache.v1.gpu_connector import utils
    from lmcache.v1.gpu_connector.kv_format import (
        describe_shape,
        get_spec,
        get_spec_class,
    )

    from lmcache_hcu.v1.gpu_connector.kv_format.specs.hcu_asymmetric import (
        HCUAsymmetricSpec,
    )

    pairs = make_pairs()
    fmt = lmc_ops.EngineKVFormat.HCU_ASYMMETRIC

    assert get_spec_class(fmt) is HCUAsymmetricSpec
    assert isinstance(get_spec(pairs, fmt), HCUAsymmetricSpec)

    assert lmc_ops.is_layer_list(fmt)
    assert not lmc_ops.is_cross_layer(fmt)
    assert not lmc_ops.is_kv_list(fmt)
    assert not lmc_ops.is_mla(fmt)

    assert describe_shape(fmt) == (
        "NL x (K:[NB, NH, BS, HS], V:[NB, NH, HS, BS])"
    )

    assert utils.get_concrete_engine_kv_shape(pairs, fmt) == (
        "3 x (K:[8, 4, 64, 128], V:[8, 4, 128, 64])"
    )

    assert utils.get_num_layers(pairs, fmt) == 3
    assert utils.get_num_blocks(pairs, fmt) == 8
    assert utils.get_num_heads(pairs, fmt) == 4
    assert utils.get_block_size(pairs, fmt) == 64
    assert utils.get_head_size(pairs, fmt) == 128

    assert utils.resolve_block_stride_and_log_layout(
        pairs, fmt, layer_idx=0, group_idx=0
    ) is None

    desc = utils.make_page_buffer_shape_desc(
        pairs,
        fmt,
        layer_idx=0,
        num_layers_in_group=3,
        num_blocks=8,
        block_size=64,
    )

    assert desc.kv_size == 2
    assert desc.nl == 3
    assert desc.nb == 8
    assert desc.bs == 64
    assert desc.nh == 4
    assert desc.hs == 128
    assert desc.element_size == 2
    assert desc.block_stride_elems == 0

    assert utils.get_group_data_ptrs(
        pairs, fmt, [0, 1, 2]
    ) == [
        pairs[0][0].data_ptr(),
        pairs[1][0].data_ptr(),
        pairs[2][0].data_ptr(),
        pairs[0][1].data_ptr(),
        pairs[1][1].data_ptr(),
        pairs[2][1].data_ptr(),
    ]


def test_hcu_fallback_metadata():
    from lmcache import python_ops_fallback as fallback

    fmt = fallback.EngineKVFormat.HCU_ASYMMETRIC

    assert int(fmt) == 11
    assert fallback.GPUKVFormat is fallback.EngineKVFormat

    assert fallback.is_layer_list(fmt)
    assert not fallback.is_cross_layer(fmt)
    assert not fallback.is_kv_list(fmt)
    assert not fallback.is_mla(fmt)

    assert fallback.is_mla(
        fallback.EngineKVFormat.NL_X_NB_BS_HS
    )
