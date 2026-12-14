# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Runtime adaptation of the MP worker KV cache registration."""

from __future__ import annotations

import os

import torch


def _send_register_kv_caches_request(
    self,
    kv_caches: dict[str, torch.Tensor],
) -> None:
    """Submit a REGISTER_KV_CACHE request and wait for the response.

    Shared by the public ``register_kv_caches`` entry point and the
    heartbeat recovery path (``_reregister_kv_caches_callback``).

    Args:
        kv_caches: The KV cache dict to register.

    Raises:
        ConnectionError: if the server does not respond within
            mq_timeout.
    """
    from lmcache.integration.vllm.vllm_multi_process_adapter import (
        create_transfer_context,
        logger,
        send_lmcache_request,
        vllm_layout_hints,
    )

    self.kv_caches = kv_caches
    layout_hints = vllm_layout_hints()
    register_caches = kv_caches

    # HCU custom flash attention uses separate asymmetric K/V tensors.
    if any(
        isinstance(layer, (tuple, list))
        for layer in kv_caches.values()
    ):
        from lmcache_hcu.v1.gpu_connector.kv_format.hcu_asymmetric import (
            flatten_hcu_kv_pairs,
        )

        if (
            torch.version.hip is None
            or os.environ.get(
                "VLLM_HCU_USE_CUSTOM_FLASH_ATTN", "False"
            ).lower() not in ("true", "1")
        ):
            raise ValueError(
                "Separate K/V registration requires HCU custom flash attention"
            )

        pairs = list(kv_caches.values())
        flat = flatten_hcu_kv_pairs(pairs)

        if flat[0].device.type != "cuda":
            raise ValueError("Expected HCU GPU KV tensors")

        register_caches = {
            f"{name}.{part}": flat[2 * i + j]
            for i, name in enumerate(kv_caches)
            for j, part in enumerate(("key", "value"))
        }

        # NHD/HND alone cannot describe HCU asymmetric K/V.
        layout_hints.pop("kv_layout", None)
        layout_hints["hcu_asymmetric_num_layers"] = len(pairs)

        logger.debug(
            "HCU asymmetric KV registration: %d layers, %d tensors",
            len(pairs),
            len(register_caches),
        )

    transfer_ctx = create_transfer_context(
        register_caches, mode=self._mp_transfer_mode
    )

    if "hcu_asymmetric_num_layers" in layout_hints:
        from lmcache.v1.multiprocess.transfer_context import (
            LMCacheDrivenTransferContext,
        )

        if not isinstance(
            transfer_ctx, LMCacheDrivenTransferContext
        ):
            raise ValueError(
                "HCU asymmetric KV requires lmcache-driven transfer"
            )

    self.transfer_ctx = transfer_ctx
    try:
        # Register on the local, not self.transfer_ctx: a concurrent
        # shutdown() may null self.transfer_ctx between publish and this
        # call. The local is always non-None.
        transfer_ctx.register(
            self.instance_id,
            register_caches,
            self.model_name,
            self.world_size,
            self.blocks_in_chunk,
            self.mq_client,
            self._mq_timeout,
            send_request=send_lmcache_request,
            layout_hints=layout_hints,
            engine_group_infos=self.engine_group_infos,
        )
    except TimeoutError:
        raise ConnectionError(
            "LMCache server did not respond to "
            "register_kv_caches within "
            f"{self._mq_timeout}s. Is the server running?"
        ) from None


_installed = False


def install() -> None:
    """Patch the original MP worker registration method."""

    global _installed

    if _installed:
        return

    from lmcache.integration.vllm.vllm_multi_process_adapter import (
        LMCacheMPWorkerAdapter,
    )

    LMCacheMPWorkerAdapter._send_register_kv_caches_request = (
        _send_register_kv_caches_request
    )

    _installed = True
