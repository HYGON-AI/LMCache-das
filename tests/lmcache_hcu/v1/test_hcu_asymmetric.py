# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import pytest
import torch
import lmcache.c_ops as ops


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16]
)
@pytest.mark.parametrize(
    "memory", ["cpu", "gpu"]
)
@pytest.mark.parametrize(
    "skip", [0, 2, 5]
)
@pytest.mark.parametrize(
    "backend", ["native", "connector"]
)
def test_asymmetric_transfer(dtype, memory, skip, backend, monkeypatch):
    torch.manual_seed(42)

    device = torch.device("cuda:0")

    layers = 3
    nb = 4
    nh = 4
    bs = 64
    hs = 128
    nt = 5

    hidden = nh * hs

    keys = []
    values = []

    # Simulate the shared storage and non-zero storage_offset
    # observed in the real HCU vLLM KV cache.
    for _ in range(layers):
        storage = torch.empty(
            (2, nb, nh, bs, hs),
            device=device,
            dtype=dtype,
        )

        key = storage[0]
        value = storage[1].view(nb, nh, hs, bs)

        key.normal_()
        value.normal_()

        keys.append(key)
        values.append(value)

    key_ptrs = torch.tensor(
        [k.data_ptr() for k in keys],
        dtype=torch.int64,
        device=device,
    )

    value_ptrs = torch.tensor(
        [v.data_ptr() for v in values],
        dtype=torch.int64,
        device=device,
    )

    slot_list = [65, -1, 0, 255, 63]

    slots = torch.tensor(
        slot_list,
        device=device,
        dtype=torch.int64,
    )

    shape = (2, layers, nt, hidden)

    def make_buffer():
        if memory == "cpu":
            return torch.empty(
                shape, dtype=dtype, pin_memory=True
            )

        return torch.empty(
            shape, dtype=dtype, device=device
        )

    if backend == "connector":
        from lmcache.v1.gpu_connector.gpu_connectors import (
            VLLMPagedMemGPUConnectorV2,
        )

        monkeypatch.setenv(
            "VLLM_HCU_USE_CUSTOM_FLASH_ATTN", "1"
        )

        connector = VLLMPagedMemGPUConnectorV2(
            hidden_dim_size=hidden,
            num_layers=layers,
            use_gpu=False,
            use_mla=False,
        )

        assert connector.hcu_use_custom_flash_attn

        pairs = [
            [k, v] for k, v in zip(keys, values)
        ]

        pointers = connector._initialize_pointers(pairs)

        assert isinstance(pointers, tuple)

        assert torch.equal(pointers[0], key_ptrs)
        assert torch.equal(pointers[1], value_ptrs)

        # Unchanged KV storage should reuse the pointer pair.
        assert connector._initialize_pointers(pairs) is pointers

    def transfer(buffer, direction):
        if backend == "connector":
            connector._transfer_kv(
                buffer,
                pointers,
                slots,
                direction,
                skip_prefix_n_tokens=skip,
            )

            torch.cuda.synchronize(device)
            return

        ops.multi_layer_kv_transfer_asymmetric(
            buffer,
            key_ptrs,
            value_ptrs,
            slots,
            device,
            nh,
            hs,
            bs,
            nb,
            direction,
            skip,
        )
        torch.cuda.synchronize(device)

    # ----------------------------
    # Independent D2H verification
    # ----------------------------
    buffer = make_buffer()
    buffer.fill_(-7)

    expected = torch.full(
        shape, -7, dtype=dtype
    )

    for t, slot in enumerate(slot_list):
        if t < skip or slot < 0:
            continue

        block, offset = divmod(slot, bs)

        for l in range(layers):
            expected[0, l, t] = (
                keys[l][block, :, offset, :]
                .reshape(-1).cpu()
            )

            expected[1, l, t] = (
                values[l][block, :, :, offset]
                .reshape(-1).cpu()
            )

    transfer(buffer, ops.TransferDirection.D2H)

    assert torch.equal(
        buffer[0].cpu(), expected[0]
    ), "D2H Key mismatch"

    assert torch.equal(
        buffer[1].cpu(), expected[1]
    ), "D2H Value mismatch"

    # ----------------------------
    # Independent H2D verification
    # ----------------------------
    source = make_buffer()

    source.copy_(
        torch.randn(shape, dtype=dtype)
    )

    source_cpu = source.cpu().clone()

    expected_keys = [
        k.cpu().clone() for k in keys
    ]

    expected_values = [
        v.cpu().clone() for v in values
    ]

    for t, slot in enumerate(slot_list):
        if t < skip or slot < 0:
            continue

        block, offset = divmod(slot, bs)

        for l in range(layers):
            expected_keys[l][block, :, offset, :] = (
                source_cpu[0, l, t].reshape(nh, hs)
            )

            expected_values[l][block, :, :, offset] = (
                source_cpu[1, l, t].reshape(nh, hs)
            )

    transfer(source, ops.TransferDirection.H2D)

    for l in range(layers):
        assert torch.equal(
            keys[l].cpu(), expected_keys[l]
        ), f"H2D Key mismatch at layer {l}"

        assert torch.equal(
            values[l].cpu(), expected_values[l]
        ), f"H2D Value mismatch at layer {l}"
