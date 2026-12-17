# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tests for HCU MP worker KV cache registration."""

from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.v1.kv_cache_interface import FullAttentionSpec

from lmcache_hcu.integration.vllm.lmcache_hcu_mp_connector import (
    LMCacheHcuMPConnector,
)
from lmcache.integration.vllm import (
    lmcache_mp_connector as connector_module,
    vllm_multi_process_adapter as adapter,
)

from lmcache.integration.vllm.kv_cache_groups import (
    EngineGroupInfo,
)

from lmcache.v1.multiprocess.transfer_context import (
    LMCacheDrivenTransferContext,
)


def make_caches(dtype, asymmetric=True):
    caches = {}

    for i in range(2):
        if asymmetric:
            caches[f"layer{i}"] = [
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
        else:
            caches[f"layer{i}"] = torch.empty(
                (2, 8, 64, 4, 128),
                dtype=dtype,
                device="cuda",
            )

    return caches


def make_worker(chunk_size=256):
    worker = SimpleNamespace(
        instance_id=1,
        model_name="hcu-test-model",
        world_size=1,
        lmcache_tokens_per_chunk=chunk_size,
        blocks_in_chunk=4,
        mq_client=Mock(),
        _mq_timeout=5,
        _mp_transfer_mode="lmcache-driven",
        transfer_ctx=None,
    )

    cls = adapter.LMCacheMPWorkerAdapter

    worker.register_kv_caches = MethodType(
        cls.register_kv_caches,
        worker,
    )

    worker._send_register_kv_caches_request = MethodType(
        cls._send_register_kv_caches_request,
        worker,
    )

    return worker


def mock_transfer_context(monkeypatch):
    context = Mock(spec=LMCacheDrivenTransferContext)

    factory = Mock(return_value=context)

    monkeypatch.setattr(
        adapter,
        "create_transfer_context",
        factory,
    )

    monkeypatch.setattr(
        adapter,
        "vllm_layout_hints",
        lambda: {"kv_layout": "NHD"},
    )

    monkeypatch.setattr(
        connector_module,
        "vllm_layout_hints",
        lambda: {"kv_layout": "NHD"},
    )

    return context, factory


def make_engine_groups():
    return [
        EngineGroupInfo(
            engine_group_id=0,
            layer_indices=(0, 1),
            tokens_per_block=64,
            sw_size_tokens=-1,
        )
    ]


@pytest.mark.parametrize(
    "asymmetric, dtype",
    [
        (True, torch.bfloat16),
        (True, torch.float16),
        (False, torch.bfloat16),
    ],
)
def test_general_mp_registration(
    asymmetric,
    dtype,
    monkeypatch,
):
    monkeypatch.setenv(
        "VLLM_HCU_USE_CUSTOM_FLASH_ATTN",
        "1" if asymmetric else "0",
    )

    caches = make_caches(dtype, asymmetric)

    worker = make_worker()

    context, factory = mock_transfer_context(monkeypatch)

    spec = FullAttentionSpec(
        block_size=64,
        num_kv_heads=4,
        head_size=128,
        dtype=dtype,
    )

    config = SimpleNamespace(
        num_blocks=8,
        has_mamba_layers=False,
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=list(caches),
                kv_cache_spec=spec,
            )
        ],
    )

    connector = SimpleNamespace(
        _kv_cache_config=config,
        worker_adapter=worker,
    )

    # Use the actual general MP connector entry point.
    LMCacheHcuMPConnector.register_kv_caches(
        connector,
        caches,
    )

    factory.assert_called_once()
    context.register.assert_called_once()

    assert worker.transfer_ctx is context

    args = context.register.call_args.args
    kwargs = context.register.call_args.kwargs

    registered = args[1]
    hints = kwargs["layout_hints"]
    groups = kwargs["engine_group_infos"]

    assert len(groups) == 1
    assert groups[0].tokens_per_block == 64
    assert tuple(groups[0].layer_indices) == (0, 1)

    assert args[0] == worker.instance_id
    assert args[2] == worker.model_name
    assert args[3] == worker.world_size
    assert args[4] == worker.blocks_in_chunk
    assert args[5] is worker.mq_client
    assert args[6] == worker._mq_timeout

    assert kwargs["send_request"] is adapter.send_lmcache_request

    assert factory.call_args.args[0] is registered
    assert factory.call_args.kwargs["mode"] == "lmcache-driven"

    if asymmetric:
        assert list(registered) == [
            "layer0.key",
            "layer0.value",
            "layer1.key",
            "layer1.value",
        ]

        for name, (key, value) in caches.items():
            assert registered[f"{name}.key"] is key
            assert registered[f"{name}.value"] is value

        assert hints["hcu_asymmetric_num_layers"] == 2
        assert "kv_layout" not in hints

    else:
        assert list(registered) == list(caches)

        for name, tensor in caches.items():
            assert registered[name] is tensor

        assert hints["kv_layout"] == "NHD"
        assert "hcu_asymmetric_num_layers" not in hints

    # The shared registration path must also work on re-registration.
    # This does not start the actual heartbeat thread.
    worker._send_register_kv_caches_request(worker.kv_caches)

    assert context.register.call_count == 2
    assert factory.call_count == 2

    second = context.register.call_args.args[1]

    assert list(second) == list(registered)

    for name in registered:
        assert second[name] is registered[name]


@pytest.mark.parametrize(
    "case, message",
    [
        ("disabled", "requires HCU custom flash attention"),
        ("invalid_shape", "Invalid HCU Value shape"),
        ("wrong_context", "requires lmcache-driven transfer"),
        ("chunk_alignment", "must be a multiple"),
    ],
)
def test_worker_registration_rejects_invalid_input(
    case,
    message,
    monkeypatch,
):
    monkeypatch.setenv(
        "VLLM_HCU_USE_CUSTOM_FLASH_ATTN", "1"
    )

    worker = make_worker()

    caches = make_caches(torch.bfloat16)

    context, factory = mock_transfer_context(monkeypatch)

    if case == "disabled":
        monkeypatch.setenv(
            "VLLM_HCU_USE_CUSTOM_FLASH_ATTN", "0"
        )

    elif case == "invalid_shape":
        caches["layer0"][1] = torch.empty_like(
            caches["layer0"][0]
        )

    elif case == "wrong_context":
        context = Mock()
        factory.return_value = context

    elif case == "chunk_alignment":
        worker.lmcache_tokens_per_chunk = 250

    with pytest.raises(ValueError, match=message):
        worker.register_kv_caches(
            caches,
            engine_group_infos=make_engine_groups(),
        )

    context.register.assert_not_called()

    if case == "wrong_context":
        factory.assert_called_once()
    else:
        factory.assert_not_called()


def test_worker_registration_timeout(monkeypatch):
    monkeypatch.setenv(
        "VLLM_HCU_USE_CUSTOM_FLASH_ATTN", "1"
    )

    worker = make_worker()
    caches = make_caches(torch.bfloat16)

    context, _ = mock_transfer_context(monkeypatch)

    context.register.side_effect = TimeoutError

    with pytest.raises(
        ConnectionError,
        match="LMCache server did not respond",
    ):
        worker.register_kv_caches(
            caches,
            engine_group_infos=make_engine_groups(),
        )
