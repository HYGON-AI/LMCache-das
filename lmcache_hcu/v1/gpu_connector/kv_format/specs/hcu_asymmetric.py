# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""HCU asymmetric paged KV cache geometry."""

import torch

from lmcache.v1.gpu_connector.kv_format.specs.base import KVFormatSpec
import lmcache.c_ops as lmc_ops


class HCUAsymmetricSpec(KVFormatSpec):
    engine_kv_format = lmc_ops.EngineKVFormat.HCU_ASYMMETRIC
    attention_backends = ("HCU Custom Flash Attention",)

    def num_layers(self) -> int:
        return len(self.kv_caches)

    def num_blocks(self) -> int:
        return self.kv_caches[0][0].shape[0]

    def block_size(self, layer_idx: int = 0) -> int:
        return self.kv_caches[layer_idx][0].shape[2]

    def page_buffer_size(self) -> int:
        return self.num_blocks() * self.block_size()

    def num_heads(self, layer_idx: int = 0) -> int:
        return self.kv_caches[layer_idx][0].shape[1]

    def hidden_dim(self, layer_idx: int = 0) -> int:
        return self.num_heads(layer_idx) * self.head_size(layer_idx)

    def head_size(self, layer_idx: int = 0) -> int:
        return self.kv_caches[layer_idx][0].shape[3]

    def tokens_per_layer(self) -> int:
        return self.page_buffer_size()

    def elements_per_layer(self) -> int:
        k, v = self.kv_caches[0]
        return k.numel() + v.numel()

    def dtype(self, layer_idx: int = 0) -> torch.dtype:
        return self.kv_caches[layer_idx][0].dtype

    def data_ptrs(self, layer_indices: list[int]) -> list[int]:
        keys = [
            self.kv_caches[i][0].data_ptr()
            for i in layer_indices
        ]
        values = [
            self.kv_caches[i][1].data_ptr()
            for i in layer_indices
        ]
        return keys + values
