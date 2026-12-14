# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Runtime adaptation of GPU cache contexts for HCU."""

from __future__ import annotations

from collections.abc import Sequence

from lmcache.utils import EngineType
from lmcache.v1.platform.cuda import cache_context as upstream
from lmcache.v1.platform.cuda.cache_context import (
    EngineGroupInfo,
    KVCache,
    LayoutHints,
)

def _gpu_cache_context_init(
    self,
    kv_caches: KVCache,
    lmcache_tokens_per_chunk: int = 256,
    layout_hints: LayoutHints | None = None,
    engine_group_infos: Sequence[EngineGroupInfo] = (),
    engine_type: EngineType = EngineType.VLLM,
    separate_object_groups: bool = True,
):
    from lmcache.v1.platform.cuda.cache_context import (
        KVLayerGroupsManager,
        _TempGPUBuffer,
        engine_group_layer_indices,
        get_device,
        get_gds_context,
        get_group_data_ptrs,
        list_to_gpu_tensor,
        logger,
        normalize_and_discover_per_layer_formats,
        torch,
        torch_dev,
        unwrap_kv_cache_tensors,
    )

    unwrapped = unwrap_kv_cache_tensors(kv_caches)
    hcu_num_layers = (layout_hints or {}).get(
        "hcu_asymmetric_num_layers"
    )

    if hcu_num_layers is not None:
        from lmcache_hcu.v1.gpu_connector.kv_format.hcu_asymmetric import (
            restore_hcu_kv_pairs,
        )
        import lmcache.c_ops as lmc_ops

        if torch.version.hip is None or engine_type != EngineType.VLLM:
            raise ValueError("HCU asymmetric layout requires HIP and vLLM")

        kv_caches_norm = restore_hcu_kv_pairs(
            unwrapped, hcu_num_layers
        )

        if kv_caches_norm[0][0].device.type != "cuda":
            raise ValueError("Expected HCU GPU KV tensors")

        engine_kv_formats = [
            lmc_ops.EngineKVFormat.HCU_ASYMMETRIC
        ] * hcu_num_layers

        logger.info(
            "Engine KV Format: HCU_ASYMMETRIC, layers=%d",
            hcu_num_layers,
        )
    else:
        kv_caches_norm, engine_kv_formats = (
            normalize_and_discover_per_layer_formats(
                unwrapped,
                engine_group_layer_indices(engine_group_infos),
                engine_type,
                layout_hints,
            )
        )
    self.device_ = get_device(kv_caches_norm)
    num_layers_val = len(engine_kv_formats)

    kv_layer_groups_manager = KVLayerGroupsManager(
        kv_caches_norm,
        engine_kv_formats=engine_kv_formats,
        engine_group_infos=engine_group_infos,
        lmcache_tokens_per_chunk=lmcache_tokens_per_chunk,
        separate_object_groups=separate_object_groups,
    )

    # Pre-allocated GPU buffer for block IDs (up to 1M elements).
    # The caller copies block_ids into this buffer before launching the
    # block-level kernel. Single-thread assumption: no lock needed.
    _MAX_BLOCK_IDS = 1 << 20
    block_ids_buffer = torch.empty(
        _MAX_BLOCK_IDS, dtype=torch.long, device=self.device_
    )

    super(upstream.GPUCacheContext, self).__init__(
        kv_caches=kv_caches_norm,
        device=self.device_,
        num_layers=num_layers_val,
        kv_layer_groups_manager=kv_layer_groups_manager,
        block_ids_buffer=block_ids_buffer,
        lmcache_tokens_per_chunk=lmcache_tokens_per_chunk,
    )

    self.group_kv_pointers_: list[torch.Tensor] = []
    for idx, group in enumerate(self.kv_layer_groups_manager_.kv_layer_groups):
        ptrs = get_group_data_ptrs(
            self.kv_caches_, self.get_engine_kv_format(idx), group.layer_indices
        )
        self.group_kv_pointers_.append(list_to_gpu_tensor(ptrs, self.device_))

    # Temporary GPU buffer for transfers — a single flat uint8 buffer
    self._temp_buffer = _TempGPUBuffer(
        kv_layer_groups_manager=self.kv_layer_groups_manager_,
        lmcache_tokens_per_chunk=lmcache_tokens_per_chunk,
        device=self.device_,
        max_batch_size=4,
    )

    # GPU streams
    self.cuda_stream_ = torch_dev.Stream(device=self.device_)

    # Register the staging buffer with the GDS cuFile context on the
    # context's CUDA stream.
    with torch_dev.stream(self.cuda_stream_):
        get_gds_context().register_gpu_buffer(self._temp_buffer.buffer)

    # Third Party
    import cupy

    self.cupy_stream_: "cupy.cuda.Stream" = cupy.cuda.ExternalStream(
        self.cuda_stream_.cuda_stream, self.device_.index
    )

    # Extra initialization
    if cupy.cuda.runtime.is_hip:
        self.cuda_stream_.synchronize()
        logger.info(
            "Initialized HIP stream on device %s", str(self.device_)
        )
    else:
        self.cupy_stream_.launch_host_func(
            lambda logger: logger.info(
                "Initialized cuda stream on device %s", str(self.device_)
            ),
            logger,
        )


def _plain_gpu_cache_context_init(self, kv_caches: KVCache, lmcache_tokens_per_chunk: int = 256):
    from lmcache.v1.platform.cuda.cache_context import (
        logger,
        torch,
        torch_dev,
        unwrap_kv_cache_tensors,
    )

    assert len(kv_caches) == 1, (
        "PlainGPUCacheContext only supports a single KV cache tensor"
    )

    # KV cache basics
    self._kv_cache = unwrap_kv_cache_tensors(kv_caches)[0]
    self._device = self._kv_cache.device

    # Shape related
    shape = self._kv_cache.shape
    assert len(shape) == 4, "Expected [2, L, T, D] for plain GPU cache"

    self._num_layers = shape[1]
    self._num_tokens = shape[2]
    self._hidden_dim_size = shape[3]

    # Temporary buffer
    tmp_buffer_shape = self.get_kv_buffer_shape(lmcache_tokens_per_chunk)
    self._tmp_gpu_buffer = torch.empty(
        tmp_buffer_shape, dtype=self.dtype, device=self.device
    )

    # GPU streams
    self._cuda_stream = torch_dev.Stream(device=self._device)
    # Third Party
    import cupy

    self._cupy_stream: "cupy.cuda.Stream" = cupy.cuda.ExternalStream(
        self._cuda_stream.cuda_stream, self._device.index
    )

    # Extra initialization
    if cupy.cuda.runtime.is_hip:
        self._cuda_stream.synchronize()
        logger.info(
            "Initialized HIP stream on device %s", str(self._device)
        )
    else:
        self._cupy_stream.launch_host_func(
            lambda logger: logger.info(
                "Initialized cuda stream on device %s", str(self._device)
            ),
            logger,
        )


_installed = False


def install() -> None:
    """Patch cache context constructors in place."""

    global _installed

    if _installed:
        return

    upstream.GPUCacheContext.__init__ = (
        _gpu_cache_context_init
    )

    upstream.PlainGPUCacheContext.__init__ = (
        _plain_gpu_cache_context_init
    )

    _installed = True
