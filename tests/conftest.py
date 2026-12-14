# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Pytest bootstrap for LMCache-HCU tests that reuse upstream LMCache fixtures."""
from __future__ import annotations

# Third Party
import pytest

# Local
from .bootstrap import TEST_ALIAS, prepare_environment


try:
    import lmcache_hcu

    lmcache_hcu.apply_vllm_patches()
    prepare_environment()
except Exception as exc:
    pytest.exit(f"LMCache-HCU test bootstrap failed: {exc}", returncode=1)


pytest_plugins = [f"{TEST_ALIAS}.conftest"]