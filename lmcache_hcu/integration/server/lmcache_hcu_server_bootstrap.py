# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Activate HCU runtime patches for LMCache MP mode."""

import logging
import os
import sys


class _BootstrapLoader:
    def __init__(self, loader, finder):
        self.loader = loader
        self.finder = finder

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def exec_module(self, module):
        sys.meta_path.remove(self.finder)

        module.__loader__ = self.loader
        module.__spec__.loader = self.loader

        # Initialize the upstream backend before applying patches.
        self.loader.exec_module(module)

        import lmcache_hcu

        lmcache_hcu.apply_runtime_patches()

        if lmcache_hcu.LMCACHE_HCU_PATCHED:
            logging.getLogger("lmcache").info(
                "LMCache-HCU server runtime patches activated"
            )


class _MPLoader(_BootstrapLoader):
    """Activate vLLM patches before importing the MP connector."""

    def exec_module(self, module):
        sys.meta_path.remove(self.finder)

        module.__loader__ = self.loader
        module.__spec__.loader = self.loader

        import lmcache_hcu

        lmcache_hcu.apply_vllm_patches()

        import torch

        if (
            torch.version.hip is not None
            and not lmcache_hcu.LMCACHE_HCU_VLLM_PATCHED
        ):
            raise RuntimeError(
                "HCU MP runtime patches are not initialized"
            )

        if lmcache_hcu.LMCACHE_HCU_VLLM_PATCHED:
            logging.getLogger("lmcache").info(
                "LMCache-HCU MP connector runtime patches activated"
            )

        self.loader.exec_module(module)


class _BootstrapFinder:
    def __init__(self, fullname, loader_cls):
        self.fullname = fullname
        self.loader_cls = loader_cls

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.fullname:
            return None

        for finder in tuple(sys.meta_path):
            if finder is self:
                continue

            find_spec = getattr(finder, "find_spec", None)

            if find_spec is None:
                continue

            spec = find_spec(fullname, path, target)

            if spec is not None:
                if spec.loader is None:
                    raise ImportError(
                        "LMCache loader unavailable"
                    )

                spec.loader = self.loader_cls(
                    spec.loader, self
                )

                return spec

        return None



def _register(fullname, loader_cls):
    if fullname in sys.modules:
        raise RuntimeError(
            f"{fullname} imported before HCU bootstrap"
        )

    if any(
        isinstance(finder, _BootstrapFinder)
        and finder.fullname == fullname
        for finder in sys.meta_path
    ):
        return

    sys.meta_path.insert(
        0, _BootstrapFinder(fullname, loader_cls)
    )


def install():
    """Register lazy MP server and connector import handlers."""

    _register(
        "lmcache.integration.vllm.lmcache_mp_connector",
        _MPLoader,
    )

    if (
        sys.argv
        and os.path.basename(sys.argv[0]) == "lmcache"
        and sys.argv[1:2] == ["server"]
    ):
        _register("lmcache", _BootstrapLoader)
