# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Runtime adaptation of the vLLM V2 GPU connector."""

from __future__ import annotations

from functools import wraps
import os

from lmcache_hcu.v1.gpu_connector.kv_format import layout_patch

if not layout_patch._installed:
    raise RuntimeError(
        "Install the HCU KV format patch before importing the V2 patch"
    )

from lmcache.v1.gpu_connector import gpu_connectors as upstream
from lmcache.v1.gpu_connector.gpu_connectors import (
    DiscoverableKVCache,
    EngineType,
    MemoryFormat,
    MemoryObj,
    _lmcache_nvtx_annotate,
    get_block_size,
    get_device,
    get_head_size,
    get_num_blocks,
    lmc_ops,
    logger,
    normalize_kv_and_discover_format,
    torch,
)


class VLLMPagedMemGPUConnectorV2:
    def _initialize_pointers(
        self, kv_caches: DiscoverableKVCache
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        self.device = get_device(kv_caches)

        assert self.device.type == "cuda", "The device should be CUDA."

        if self.hcu_use_custom_flash_attn and not self.use_mla:
            return self._initialize_asymmetric_pointers(kv_caches)

        idx = self.device.index
        if idx in self.kv_cache_pointers_on_gpu:
            return self.kv_cache_pointers_on_gpu[idx]

        self.engine_kv_format, kv_caches = normalize_kv_and_discover_format(
            kv_caches, EngineType.VLLM, layout_hints=self.layout_hints
        )

        self.kv_cache_pointers.numpy()[:] = [t.data_ptr() for t in kv_caches]
        self.kv_cache_pointers_on_gpu[idx] = torch.empty(
            self.num_layers, dtype=torch.int64, device=self.device
        )
        self.kv_cache_pointers_on_gpu[idx].copy_(self.kv_cache_pointers)
        self.num_blocks = get_num_blocks(kv_caches, self.engine_kv_format)
        self.block_size = get_block_size(kv_caches, self.engine_kv_format)
        self.page_buffer_size = self.num_blocks * self.block_size
        self.head_size = get_head_size(kv_caches, self.engine_kv_format)

        return self.kv_cache_pointers_on_gpu[idx]

    def _initialize_asymmetric_pointers(self, kv_caches):
        """Initialize separate K/V pointers for HCU asymmetric KV."""

        if len(kv_caches) != self.num_layers:
            raise ValueError("HCU KV layer count mismatch")

        first = kv_caches[0]

        if (
            not isinstance(first, list)
            or len(first) != 2
            or not all(isinstance(t, torch.Tensor) for t in first)
        ):
            raise ValueError("Expected HCU [Key, Value] tensors")

        key, value = first

        if key.ndim != 4 or value.ndim != 4:
            raise ValueError("Expected four-dimensional HCU KV tensors")

        nb, nh, bs, hs = key.shape

        if min(nb, nh, bs, hs) <= 0:
            raise ValueError("Invalid HCU KV dimensions")

        if bs == hs:
            raise ValueError(
                "Ambiguous HCU KV layout: block_size equals head_size"
            )

        if tuple(value.shape) != (nb, nh, hs, bs):
            raise ValueError("Unexpected HCU Value cache shape")

        if nh * hs != self.hidden_dim_size:
            raise ValueError("HCU KV hidden dimension mismatch")

        dtype = key.dtype

        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Unsupported HCU KV dtype")

        keys = []
        values = []

        for i, layer in enumerate(kv_caches):
            if (
                not isinstance(layer, list)
                or len(layer) != 2
                or not all(isinstance(t, torch.Tensor) for t in layer)
            ):
                raise ValueError(f"Invalid HCU KV layer {i}")

            k, v = layer

            if tuple(k.shape) != (nb, nh, bs, hs):
                raise ValueError(f"Invalid Key shape at layer {i}")

            if tuple(v.shape) != (nb, nh, hs, bs):
                raise ValueError(f"Invalid Value shape at layer {i}")

            for tensor in (k, v):
                if tensor.device != self.device:
                    raise ValueError(f"Device mismatch at layer {i}")

                if tensor.dtype != dtype:
                    raise ValueError(f"Dtype mismatch at layer {i}")

                if not tensor.is_contiguous():
                    raise ValueError(f"Non-contiguous KV at layer {i}")

            keys.append(k.data_ptr())
            values.append(v.data_ptr())

        signature = (
            self.device,
            dtype,
            tuple(key.shape),
            tuple(keys),
            tuple(values),
        )

        if getattr(self, "_hcu_pointer_signature", None) != signature:
            key_ptrs = torch.tensor(
                keys, dtype=torch.int64, device="cpu"
            ).to(self.device)

            value_ptrs = torch.tensor(
                values, dtype=torch.int64, device="cpu"
            ).to(self.device)

            self._hcu_pointer_pair = (key_ptrs, value_ptrs)
            self._hcu_pointer_signature = signature

            self._hcu_dtype = dtype
            self._hcu_num_blocks = nb
            self._hcu_num_heads = nh
            self._hcu_block_size = bs
            self._hcu_head_size = hs

            logger.info(
                "HCU asymmetric KV initialized: device=%s, "
                "layers=%s, blocks=%s, heads=%s, "
                "block_size=%s, head_size=%s, dtype=%s",
                self.device,
                self.num_layers,
                nb, nh, bs, hs, dtype,
            )

        return self._hcu_pointer_pair

    def _transfer_kv(
        self,
        buffer,
        pointers,
        slots,
        direction,
        skip_prefix_n_tokens=0,
    ):
        """Dispatch HCU asymmetric or original KV transfer."""

        if isinstance(pointers, tuple):
            if buffer.dtype != self._hcu_dtype:
                raise ValueError("HCU buffer dtype mismatch")

            key_ptrs, value_ptrs = pointers

            lmc_ops.multi_layer_kv_transfer_asymmetric(
                buffer,
                key_ptrs,
                value_ptrs,
                slots,
                self.device,
                self._hcu_num_heads,
                self._hcu_head_size,
                self._hcu_block_size,
                self._hcu_num_blocks,
                direction,
                skip_prefix_n_tokens=skip_prefix_n_tokens,
            )

            return

        # Keep the original upstream transfer path.
        lmc_ops.multi_layer_kv_transfer(
            buffer,
            pointers,
            slots,
            self.device,
            self.page_buffer_size,
            direction,
            self.engine_kv_format,
            block_size=self.block_size,
            head_size=self.head_size,
            skip_prefix_n_tokens=skip_prefix_n_tokens,
        )

    @_lmcache_nvtx_annotate
    def to_gpu(self, memory_obj: MemoryObj, start: int, end: int, **kwargs):
        """Expect a kwarg 'kvcaches' which is a nested tuple of K and V tensors.
        The kvcaches should correspond to the "WHOLE token sequence".

        Note:
          1. This function expects the 'slot_mapping' is a "full slot mapping"
             where it's length is the same as the whole token sequence.
          2. In the case that there is prefix caching, slot_mapping will starts
             with -1s until the end of the matched prefix. The start and end
             should NEVER overlap with the prefix caching (which means the
             underlying CUDA kernel will never see -1 in slot_mapping)


        :raises ValueError: If 'kvcaches' is not provided in kwargs.
        :raises AssertionError: If the memory object does not have a tensor.
        :raises ValueError: If 'slot_mapping' is not provided in kwargs.
        """
        assert memory_obj.tensor is not None

        self.initialize_kvcaches_ptr(**kwargs)

        assert self.kvcaches is not None, (
            "kvcaches should be provided in kwargs or initialized beforehand."
        )

        if self.use_mla:
            if memory_obj.metadata.fmt != MemoryFormat.KV_MLA_FMT:
                raise ValueError(
                    "The memory object should be in KV_MLA_FMT format in"
                    " order to be processed by VLLMPagedMemGPUConnector"
                )
        else:
            if memory_obj.metadata.fmt != MemoryFormat.KV_2LTD:
                raise ValueError(
                    "The memory object should be in KV_2LTD format in"
                    " order to be processed by VLLMPagedMemGPUConnector"
                )

        if "slot_mapping" not in kwargs:
            raise ValueError("'slot_mapping' should be provided in kwargs.")

        slot_mapping: torch.Tensor = kwargs["slot_mapping"]

        kv_cache_pointers = self._initialize_pointers(self.kvcaches)

        # avoid read/write stream race condition for shared block
        # this will only be potentially non-zero for the first
        # block lmcache is transferring back
        vllm_cached = kwargs.get("vllm_cached_tokens", 0)
        skip_prefix_n_tokens = min(end - start, max(0, vllm_cached - start))

        self._transfer_kv(
            memory_obj.tensor,
            kv_cache_pointers,
            slot_mapping[start:end],
            lmc_ops.TransferDirection.H2D,
            skip_prefix_n_tokens=skip_prefix_n_tokens,
        )

    @_lmcache_nvtx_annotate
    def from_gpu(self, memory_obj: MemoryObj, start: int, end: int, **kwargs):
        """Expect a kwarg 'kvcaches' which is a nested tuple of K and V tensors.
        The kvcaches should correspond to the "WHOLE token sequence".

        Will set the memory_obj.metadata.fmt to MemoryFormat.KV_2LTD.

        Note:
          1. This function expects the 'slot_mapping' is a "full slot mapping"
             where it's length is the same as the whole token sequence.
          2. In the case that there is prefix caching, slot_mapping will starts
             with -1s until the end of the matched prefix. The start and end
             should NEVER overlap with the prefix caching (which means the
             underlying CUDA kernel will never see -1 in slot_mapping)

        :raises ValueError: If 'kvcaches' is not provided in kwargs,
        :raises AssertionError: If the memory object does not have a tensor.
        :raises ValueError: If 'slot_mapping' is not provided in kwargs.
        """
        assert memory_obj.tensor is not None

        self.initialize_kvcaches_ptr(**kwargs)
        assert self.kvcaches is not None, (
            "kvcaches should be provided in kwargs or initialized beforehand."
        )

        if "slot_mapping" not in kwargs:
            raise ValueError("'slot_mapping' should be provided in kwargs.")

        slot_mapping: torch.Tensor = kwargs["slot_mapping"]

        kv_cache_pointers = self._initialize_pointers(self.kvcaches)

        with torch.cuda.stream(self.store_stream):
            if self.gpu_buffer is None or end - start != self.gpu_buffer.shape[2]:
                self._transfer_kv(
                    memory_obj.tensor,
                    kv_cache_pointers,
                    slot_mapping[start:end],
                    lmc_ops.TransferDirection.D2H,
                )
            else:
                # kvcaches -> gpu_buffer -> memobj
                assert self.gpu_buffer.device == self.device
                tmp_gpu_buffer = self.gpu_buffer[:, :, : end - start, :]
                self._transfer_kv(
                    tmp_gpu_buffer,
                    kv_cache_pointers,
                    slot_mapping[start:end],
                    lmc_ops.TransferDirection.D2H,
                )
                memory_obj.tensor.copy_(tmp_gpu_buffer, non_blocking=True)

        if not memory_obj.tensor.is_cuda:
            # Force a synchronize if the target buffer is NOT CUDA device
            # NOTE: for better performance, we may not want to sync for every
            # memory object
            self.store_stream.synchronize()

        if self.use_mla:
            memory_obj.metadata.fmt = MemoryFormat.KV_MLA_FMT



_installed = False


def install() -> None:
    """Patch the original V2 connector class in place."""

    global _installed

    if _installed:
        return

    cls = upstream.VLLMPagedMemGPUConnectorV2

    original_init = cls.__init__

    @wraps(original_init)
    def init(self, *args, **kwargs):
        self.hcu_use_custom_flash_attn = (
            os.environ.get(
                "VLLM_HCU_USE_CUSTOM_FLASH_ATTN", "False"
            ).lower() in ("true", "1")
        )

        original_init(self, *args, **kwargs)

    cls.__init__ = init

    for name in (
        "_initialize_pointers",
        "_initialize_asymmetric_pointers",
        "_transfer_kv",
        "to_gpu",
        "from_gpu",
    ):
        setattr(
            cls,
            name,
            getattr(VLLMPagedMemGPUConnectorV2, name),
        )

    _installed = True
