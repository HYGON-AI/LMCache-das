# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""HCU asymmetric KV cache registration helpers."""

import torch


def validate_hcu_kv_pairs(pairs):
    """Validate homogeneous HCU K/V cache pairs."""
    if not pairs:
        raise ValueError("Empty HCU KV cache")

    signature = None

    for i, pair in enumerate(pairs):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Invalid HCU KV pair at layer {i}")

        k, v = pair

        if not all(isinstance(t, torch.Tensor) for t in pair):
            raise ValueError(f"Invalid HCU KV tensor at layer {i}")

        if k.ndim != 4 or v.ndim != 4:
            raise ValueError("Expected four-dimensional HCU KV tensors")

        nb, nh, bs, hs = k.shape

        if min(nb, nh, bs, hs) <= 0 or bs == hs:
            raise ValueError("Invalid or ambiguous HCU KV shape")

        if tuple(v.shape) != (nb, nh, hs, bs):
            raise ValueError(f"Invalid HCU Value shape at layer {i}")

        if k.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Unsupported HCU KV dtype")

        if k.device != v.device or k.dtype != v.dtype:
            raise ValueError(f"K/V device or dtype mismatch at layer {i}")

        if not k.is_contiguous() or not v.is_contiguous():
            raise ValueError(f"Non-contiguous HCU KV at layer {i}")

        current = (tuple(k.shape), k.dtype, k.device)

        if signature is None:
            signature = current
        elif current != signature:
            raise ValueError(f"HCU KV geometry mismatch at layer {i}")


def flatten_hcu_kv_pairs(pairs):
    """Flatten layer-wise K/V pairs without copying tensor data."""
    validate_hcu_kv_pairs(pairs)

    return [tensor for pair in pairs for tensor in pair]


def restore_hcu_kv_pairs(tensors, num_layers):
    """Restore layer-wise K/V pairs from IPC tensors."""
    if num_layers <= 0 or len(tensors) != 2 * num_layers:
        raise ValueError("HCU KV tensor count mismatch")

    pairs = [
        [tensors[2 * i], tensors[2 * i + 1]]
        for i in range(num_layers)
    ]

    validate_hcu_kv_pairs(pairs)

    return pairs
