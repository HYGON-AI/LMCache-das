# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hygon Information Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""HCU adaptation patches for LMCache v0.5.1."""

from ._version import __version__, __version_tuple__  # noqa: F401

LMCACHE_UPSTREAM_TAG = "v0.5.1"
LMCACHE_HCU_PATCHED = False
LMCACHE_HCU_VLLM_PATCHED = False

_runtime_installing = False
_vllm_installing = False


def _patch_c_ops() -> None:
    from lmcache_hcu import c_ops

    c_ops.install()


def _patch_kv_format() -> None:
    from lmcache_hcu.v1.gpu_connector.kv_format import layout_patch

    layout_patch.install()


def _patch_gpu_connector() -> None:
    from lmcache_hcu.v1.gpu_connector import gpu_connector_patch

    gpu_connector_patch.install()


def _patch_gpu_cache_context() -> None:
    from lmcache_hcu.v1.platform.cuda import cache_context_patch

    cache_context_patch.install()


def _patch_local_disk_backend() -> None:
    from lmcache_hcu.v1.storage_backend import local_disk_backend_patch

    local_disk_backend_patch.install()


def _patch_vllm_kv_cache_groups() -> None:
    from lmcache_hcu.integration.vllm import kv_cache_group_patch

    kv_cache_group_patch.install()


def _patch_vllm_mp_worker_adapter() -> None:
    from lmcache_hcu.integration.vllm import mp_worker_adapter_patch

    mp_worker_adapter_patch.install()


def apply_runtime_patches() -> None:
    """Install common HCU GPU runtime adaptations."""

    global LMCACHE_HCU_PATCHED, _runtime_installing

    if LMCACHE_HCU_PATCHED or _runtime_installing:
        return

    _runtime_installing = True

    try:
        import torch

        if torch.version.hip is None:
            return

        import lmcache

        # Preserve the upstream CPU fallback in processes
        # without an available GPU.
        if lmcache.torch_device_type != "cuda":
            return

        _patch_c_ops()
        _patch_kv_format()
        _patch_gpu_connector()
        _patch_gpu_cache_context()
        _patch_local_disk_backend()

        LMCACHE_HCU_PATCHED = True

    finally:
        _runtime_installing = False


def apply_vllm_patches() -> None:
    """Install vLLM-specific HCU compatibility patches."""

    global LMCACHE_HCU_VLLM_PATCHED, _vllm_installing

    if LMCACHE_HCU_VLLM_PATCHED or _vllm_installing:
        return

    _vllm_installing = True

    try:
        import torch

        if torch.version.hip is None:
            return

        # Install native GPU patches first when applicable.
        apply_runtime_patches()

        import lmcache

        if (
            lmcache.torch_device_type == "cuda"
            and not LMCACHE_HCU_PATCHED
        ):
            raise RuntimeError(
                "HCU GPU runtime patches are not initialized"
            )

        _patch_vllm_kv_cache_groups()
        _patch_vllm_mp_worker_adapter()

        LMCACHE_HCU_VLLM_PATCHED = True

    finally:
        _vllm_installing = False


apply_runtime_patches()
