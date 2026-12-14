# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tests for HCU MP cache contexts and asymmetric transfers."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import lmcache.c_ops as ops

from lmcache.v1.multiprocess.group_view import (
    EngineGroupInfo,
)
from lmcache.v1.platform.cuda import cache_context


NL = 2
NB = 8
NH = 4
BS = 64
HS = 128
CHUNK = 128
HIDDEN = NH * HS


@pytest.fixture
def gds_context(monkeypatch):
    # These tests exercise cache contexts and native transfers,
    # not GDS registration or disk IO.
    gds = Mock()

    monkeypatch.setattr(
        cache_context,
        "get_gds_context",
        lambda: gds,
    )

    return gds


def make_pairs(dtype, device="cuda:0"):
    return [
        [
            torch.randn(
                (NB, NH, BS, HS),
                device=device,
                dtype=dtype,
            ),
            torch.randn(
                (NB, NH, HS, BS),
                device=device,
                dtype=dtype,
            ),
        ]
        for _ in range(NL)
    ]


def wrap_tensor(tensor):
    # Simulate the Tensor returned after IPC unwrapping.
    return SimpleNamespace(
        to_tensor=lambda: tensor,
    )


def make_context(pairs, num_layers=NL):
    flat = [
        wrap_tensor(tensor)
        for pair in pairs
        for tensor in pair
    ]

    return cache_context.GPUCacheContext(
        flat,
        lmcache_tokens_per_chunk=CHUNK,
        layout_hints={
            "hcu_asymmetric_num_layers": num_layers,
        },
        engine_group_infos=[
            EngineGroupInfo(
                engine_group_id=0,
                layer_indices=tuple(range(NL)),
                tokens_per_block=BS,
                sw_size_tokens=-1,
            )
        ],
    )


@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16, torch.float16],
)
@pytest.mark.parametrize("skip", [0, 1])
@pytest.mark.parametrize("api", ["direct", "object_group"])
def test_mp_hcu_asymmetric_transfer(
    dtype,
    skip,
    api,
    gds_context,
):
    torch.manual_seed(2026)

    device = torch.device("cuda:0")

    pairs = make_pairs(dtype)

    ctx = make_context(pairs)

    try:
        fmt = ctx.get_engine_kv_format(0)

        assert fmt == ops.EngineKVFormat.HCU_ASYMMETRIC

        # Verify layer-wise K/V reconstruction.
        for original, restored in zip(
            pairs, ctx.kv_caches_
        ):
            assert restored[0] is original[0]
            assert restored[1] is original[1]

        # Verify kernel pointer order.
        ptrs = ctx.get_kernel_group_kv_pointers(0)

        assert ptrs.cpu().tolist() == (
            [pair[0].data_ptr() for pair in pairs]
            + [pair[1].data_ptr() for pair in pairs]
        )

        desc = ctx.get_shape_desc(0)

        assert desc.kv_size == 2
        assert desc.nl == NL
        assert desc.nb == NB
        assert desc.bs == BS
        assert desc.nh == NH
        assert desc.hs == HS
        assert desc.element_size == 2
        assert desc.block_stride_elems == 0

        objects = [
            ctx.get_temp_kernel_group_buffer(i, 0)
            for i in range(2)
        ]

        for obj in objects:
            assert obj.shape == (
                2, NL, CHUNK, HIDDEN
            )
            assert obj.dtype == dtype

        # The real HIP/CuPy stream must be initialized.
        assert ctx.cupy_stream.ptr == ctx.stream.cuda_stream

        gds_context.register_gpu_buffer.assert_called_once()

        block_list = [5, 1, 7, 3]

        block_storage = torch.tensor(
            [0] + block_list,
            dtype=torch.int64,
            device=device,
        )

        block_ids = block_storage[1:]

        def transfer(direction):
            obj_ptrs = [
                obj.data_ptr() for obj in objects
            ]

            # Test-only synchronization before switching streams.
            torch.cuda.synchronize(device)

            with torch.cuda.stream(ctx.stream):
                if api == "direct":
                    ops.multi_layer_block_kv_transfer(
                        ptrs,
                        obj_ptrs,
                        block_ids,
                        device,
                        direction,
                        desc,
                        CHUNK,
                        fmt,
                        skip,
                    )

                else:
                    group = ops.KernelGroupSpec(
                        ptrs.data_ptr(),
                        obj_ptrs,
                        desc,
                        CHUNK,
                        fmt,
                        block_storage.data_ptr(),
                        block_storage.numel(),
                    )

                    launch = ops.LaunchVar(
                        0,
                        1,
                        len(block_list),
                        len(objects),
                        skip,
                    )

                    step = ops.BatchStep(
                        [], [launch]
                    )

                    ops.execute_object_group_transfer(
                        direction,
                        device,
                        4096,
                        [group],
                        [step],
                    )

            ctx.stream.synchronize()

        # Independent CPU references.
        keys_ref = [
            pair[0].cpu().clone()
            for pair in pairs
        ]

        values_ref = [
            pair[1].cpu().clone()
            for pair in pairs
        ]

        # ----------------------------------
        # D2H: Engine KV -> LMCache Buffer
        # ----------------------------------

        expected = [
            torch.full(
                (2, NL, CHUNK, HIDDEN),
                -3,
                dtype=dtype,
            )
            for _ in objects
        ]

        for obj in objects:
            obj.fill_(-3)

        blocks_per_object = CHUNK // BS

        for i, block_id in enumerate(block_list):
            if i < skip:
                continue

            obj_id = i // blocks_per_object
            start = (i % blocks_per_object) * BS
            end = start + BS

            for layer in range(NL):
                expected[obj_id][0, layer, start:end] = (
                    keys_ref[layer][block_id]
                    .permute(1, 0, 2)
                    .reshape(BS, HIDDEN)
                )

                expected[obj_id][1, layer, start:end] = (
                    values_ref[layer][block_id]
                    .permute(2, 0, 1)
                    .reshape(BS, HIDDEN)
                )

        transfer(ops.TransferDirection.D2H)

        for actual, reference in zip(
            objects, expected
        ):
            assert torch.equal(
                actual.cpu(), reference
            ), "D2H mismatch"

        # ----------------------------------
        # H2D: LMCache Buffer -> Engine KV
        # ----------------------------------

        source_cpu = [
            torch.randn(
                (2, NL, CHUNK, HIDDEN),
                dtype=dtype,
            )
            for _ in objects
        ]

        for obj, source in zip(
            objects, source_cpu
        ):
            obj.copy_(source)

        for i, block_id in enumerate(block_list):
            if i < skip:
                continue

            obj_id = i // blocks_per_object
            start = (i % blocks_per_object) * BS
            end = start + BS

            for layer in range(NL):
                keys_ref[layer][block_id] = (
                    source_cpu[obj_id][0, layer, start:end]
                    .reshape(BS, NH, HS)
                    .permute(1, 0, 2)
                )

                values_ref[layer][block_id] = (
                    source_cpu[obj_id][1, layer, start:end]
                    .reshape(BS, NH, HS)
                    .permute(1, 2, 0)
                )

        transfer(ops.TransferDirection.H2D)

        # Check the complete cache, including untouched blocks.
        for layer in range(NL):
            assert torch.equal(
                pairs[layer][0].cpu(),
                keys_ref[layer],
            ), f"H2D Key mismatch at layer {layer}"

            assert torch.equal(
                pairs[layer][1].cpu(),
                values_ref[layer],
            ), f"H2D Value mismatch at layer {layer}"

    finally:
        ctx.close()

    gds_context.deregister_gpu_buffer.assert_called_once()


@pytest.mark.parametrize(
    "case, message",
    [
        ("count", "HCU KV tensor count mismatch"),
        ("shape", "Invalid HCU Value shape"),
        ("cpu", "Expected HCU GPU KV tensors"),
    ],
)
def test_hcu_cache_context_rejects_invalid_input(
    case,
    message,
    gds_context,
):
    device = "cpu" if case == "cpu" else "cuda:0"

    pairs = make_pairs(
        torch.bfloat16,
        device=device,
    )

    num_layers = NL

    if case == "count":
        num_layers = NL + 1

    elif case == "shape":
        pairs[0][1] = torch.empty_like(
            pairs[0][0]
        )

    with pytest.raises(ValueError, match=message):
        make_context(
            pairs,
            num_layers=num_layers,
        )

    gds_context.register_gpu_buffer.assert_not_called()


def test_plain_gpu_cache_context_hip_stream():
    tensor = torch.randn(
        (2, NL, 256, HIDDEN),
        dtype=torch.bfloat16,
        device="cuda:0",
    )

    ctx = cache_context.PlainGPUCacheContext(
        [wrap_tensor(tensor)],
        lmcache_tokens_per_chunk=CHUNK,
    )

    assert ctx.kv_cache_tensor is tensor

    assert ctx.num_layers == NL
    assert ctx.num_tokens == 256
    assert ctx.hidden_dim_size == HIDDEN

    assert ctx.get_tmp_gpu_buffer(CHUNK).shape == (
        2, NL, CHUNK, HIDDEN
    )

    assert ctx.cupy_stream.ptr == ctx.stream.cuda_stream

    ctx.stream.synchronize()
