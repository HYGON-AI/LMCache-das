# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tests for installed LMCache-HCU native operator overrides."""

import importlib
import sys

import pytest
import torch

import lmcache
import lmcache_hcu


pytestmark = pytest.mark.skipif(
    torch.version.hip is None
    or not torch.cuda.is_available(),
    reason="HCU GPU required",
)


def test_native_operator_overrides():
    from lmcache_hcu import c_ops as proxy

    base = importlib.import_module("lmcache.c_ops")

    hcu = importlib.import_module(
        "lmcache_hcu.hcu_c_ops"
    )

    assert lmcache_hcu.LMCACHE_HCU_PATCHED

    assert lmcache.c_ops is base
    assert sys.modules["lmcache.c_ops"] is base

    assert len(proxy.HCU_OVERRIDES) == 22
    assert len(set(proxy.HCU_OVERRIDES)) == 22

    for name in proxy.HCU_OVERRIDES:
        assert getattr(base, name) is getattr(hcu, name)
        assert getattr(proxy, name) is getattr(hcu, name)

    # Preserve the upstream native interfaces outside
    # the HCU KV transfer override set.
    assert callable(base.encode_fast_new)

    assert base.GPUKVFormat is base.EngineKVFormat

    fmt = base.EngineKVFormat.HCU_ASYMMETRIC

    assert int(fmt) == 11
    assert base.is_layer_list(fmt)
    assert not base.is_mla(fmt)

    assert proxy.install() is base
