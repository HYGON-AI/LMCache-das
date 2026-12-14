# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Reuse upstream LMCache functional tests."""

from lmcache_tests.v1.test_mp_mem_kernels import (
    pytestmark,
    test_block_transfer_roundtrip,
    test_block_transfer_skip_prefix,
)
