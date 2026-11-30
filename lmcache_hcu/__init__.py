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

"""HCU adaptation patches for LMCache v0.5.6."""

from ._version import __version__, __version_tuple__  # noqa: F401

LMCACHE_UPSTREAM_TAG = "v0.5.6"
LMCACHE_HCU_PATCHED = False


def apply_runtime_patches() -> None:
    if LMCACHE_HCU_PATCHED:
        return

    # No runtime patches are currently registered.


apply_runtime_patches()
