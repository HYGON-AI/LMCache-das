# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Preserve heterogeneous KV groups across LocalDisk writes and reads."""

from functools import wraps
from types import SimpleNamespace


class _DiskWriteView:
    """Expose the raw buffer and grouped allocation layout only to LocalDisk."""

    def __init__(self, obj):
        self._obj = obj
        meta = obj.metadata
        self.metadata = SimpleNamespace(
            shape=list(meta.shapes),
            dtype=list(meta.dtypes),
            fmt=meta.fmt,
            cached_positions=meta.cached_positions,
        )

    @property
    def tensor(self):
        # The upstream validity check otherwise reshapes all groups as group 0.
        return self._obj.raw_tensor

    def __getattr__(self, name):
        # Keep byte storage and reference counts on the original object.
        return getattr(self._obj, name)


def _wrap_disk_write(method):
    @wraps(method)
    def write(self, key, memory_obj, *args, **kwargs):
        if not isinstance(memory_obj, _DiskWriteView):
            shapes = getattr(memory_obj.metadata, "shapes", None)
            if isinstance(shapes, (list, tuple)) and len(shapes) > 1:
                memory_obj = _DiskWriteView(memory_obj)
        return method(self, key, memory_obj, *args, **kwargs)

    return write


def install() -> None:
    from lmcache.v1.storage_backend.local_disk_backend import LocalDiskBackend

    if getattr(LocalDiskBackend, "_hcu_grouped_writes", False):
        return
    # Both the submission path and the disk worker check memory_obj.tensor.
    LocalDiskBackend.submit_put_task = _wrap_disk_write(
        LocalDiskBackend.submit_put_task
    )
    LocalDiskBackend.async_save_bytes_to_disk = _wrap_disk_write(
        LocalDiskBackend.async_save_bytes_to_disk
    )
    LocalDiskBackend._hcu_grouped_writes = True
