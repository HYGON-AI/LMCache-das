This repository is based on the following fixed upstream baseline:<br>

 • Upstream project: LMCache<br>
 • Upstream repository: GitHub - https://github.com/LMCache/LMCache.git: LMCache is a KV cache management layer for LLM inference.<br>
 • Upstream tag: v0.5.1<br>
 • Upstream commit: 979719d7acb9519fce692aad27ce9b7b579a34ed<br>
 • Upstream license: Apache-2.0<br>

HCU adaptations, modifications, and original contributions by Hygon Information Technology Co., Ltd. are licensed under the Apache License, Version 2.0.
Modified by Hygon Information Technology Co., Ltd.
Original copyright notices and license terms from the upstream LMCache project are retained. See LICENSE and Third-Party Notices for details.

# LMCache-HCU

LMCache-HCU is an overlay/patch package for adapting upstream LMCache to Hygon HCU / ROCm / HIP environments.

## Compatibility Matrix

Please ensure your environment matches the versions below.


| LMCache-hcu | LMCache | vLLM Version |
| :--- | :--- | :--- |
| **v0.5.1** | **v0.5.1** | **v0.21.0** |

## Design

Runtime patches are implemented in `lmcache_hcu/__init__.py`.
   - Triggered by `import lmcache_hcu`.
   - Overrides selected `lmcache.c_ops` interfaces with HCU implementations.
   - Supports asymmetric KV cache layouts and memory transfer kernels.
   - Patches the in-process GPU connector and MP GPU cache context.
   - Adds Classic Flash Attention subpaged KV cache compatibility.
   - Patches vLLM KV cache grouping and MP worker adapter compatibility.
   - Automatically activates runtime patches when running `lmcache server`.

## Important Files

```text
lmcache_hcu/
  |-- csrc/
  |   |-- pybind_hip.cpp
  |   |-- mem_kernels.cu
  |   |-- mem_kernels.cuh
  |   |-- mp_mem_kernels.cu
  |   |-- mp_mem_kernels.cuh
  |   |-- engine_kv_format.h
  |   `-- kv_transfer_types.h
  |-- lmcache_hcu/
  |   |-- integration/
  |   |   |-- server/
  |   |   |   |-- lmcache_hcu_server.pth
  |   |   |   `-- lmcache_hcu_server_bootstrap.py
  |   |   |-- vllm/
  |   |   |   |-- __init__.py
  |   |   |   |-- kv_cache_group_edits.py
  |   |   |   |-- kv_cache_group_patch.py
  |   |   |   |-- kv_cache_groups.py
  |   |   |   |-- lmcache_hcu_connector_v1.py
  |   |   |   |-- lmcache_hcu_mp_connector.py
  |   |   |   `-- mp_worker_adapter_patch.py
  |   |   `-- __init__.py
  |   |-- v1/
  |   |   |-- gpu_connector/
  |   |   |   |-- kv_format/
  |   |   |   |   |-- specs/
  |   |   |   |   |   |-- __init__.py
  |   |   |   |   |   `-- hcu_asymmetric.py
  |   |   |   |   |-- __init__.py
  |   |   |   |   |-- hcu_asymmetric.py
  |   |   |   |   `-- layout_patch.py
  |   |   |   |-- __init__.py
  |   |   |   `-- gpu_connector_patch.py
  |   |   |-- platform/
  |   |   |   |-- cuda/
  |   |   |   |   |-- __init__.py
  |   |   |   |   `-- cache_context_patch.py
  |   |   |   `-- __init__.py
  |   |   |-- storage_backend/
  |   |   |   |-- __init__.py
  |   |   |   `-- local_disk_backend_patch.py
  |   |   `-- __init__.py
  |   |-- __init__.py
  |   |-- _build_info.py
  |   |-- _version.py
  |   |-- env.py
  |   `-- c_ops.py
  |-- examples/
  |   |-- config/
  |   |   |-- 00_other_settings.yaml
  |   |   |-- 01_offload_to_CPU.yaml
  |   |   `-- 02_offload_to_local_disk.yaml
  |   `-- README.md
  |-- LICENSE
  |-- MANIFEST.in
  |-- THIRD_PARTY_NOTICES.md
  |-- pyproject.toml
  |-- README.md
  `-- setup.py
```

## Build

Typical editable install on a HCU/ROCm/DTK machine:

first install the baseline LMCache:

```bash
git clone -b v0.5.1 https://github.com/LMCache/LMCache.git
cd LMCache
# On DTK 26.04, apply once to exclude CUDA PTX from the HIP build.
git apply /path/to/lmcache-das/patches/lmcache-v0.5.1-hip.patch
PYTORCH_ROCM_ARCH="{your_rocm_arch}" \
TORCH_DONT_CHECK_COMPILER_ABI=1 \
CXX=hipcc \
BUILD_WITH_HIP=1 \
python3 -m pip install -e . --no-build-isolation
```

Then install LMCache-hcu:
```bash
cd /path/to/lmcache-das
PYTORCH_ROCM_ARCH="{your_rocm_arch}" \
TORCH_DONT_CHECK_COMPILER_ABI=1 \
CXX=hipcc \
BUILD_WITH_HIP=1 \
python3 -m pip install --no-build-isolation -e .
```


## Usage

See the [LMCache v0.5.1 test cases](docs/LMCache-v0.5.1-test-cases.md) for HCU launch
configurations for Qwen3-8B, DeepSeek-R1, GLM-5.1, and GLM-5.2 with vLLM 0.21.0.

### Multi-process (MP) Mode

Use `LMCacheHcuMPConnector` on the vLLM side for both scheduler and worker roles.
It installs HCU patches before importing the upstream MP connector. If upgrading,
replace both the connector name and module path in existing vLLM commands.
The `lmcache server` command still loads its patches automatically.

Example usage of LMCache MP Server with vLLM:

1. Start LMCache MP Server

```bash
export PYTHONHASHSEED=0

lmcache server \
  --host 127.0.0.1 \
  --port 5555 \
  --l1-size-gb 20 \
  --eviction-policy LRU
```

2. Start vLLM with LMCache MP Connector

```bash
export PYTHONHASHSEED=0

vllm serve /models/Qwen/Qwen3-8B \
  --tensor-parallel-size 8 \
  --port 20013 \
  --trust-remote-code \
  --kv-transfer-config '{"kv_connector":"LMCacheHcuMPConnector","kv_role":"kv_both","kv_connector_module_path":"lmcache_hcu.integration.vllm.lmcache_hcu_mp_connector","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":5555}}'
```

### In-process Mode

See [examples/README.md](examples/README.md) for the
in-process connector usage and configuration examples.

## Uninstall

```bash
pip uninstall lmcache-hcu
```

## Upgrade

Upgrade by uninstalling the old LMCache-HCU package first, then installing the new version.

Recommended flow:

```bash
# 1. Remove the old package.
pip uninstall lmcache-hcu

# 2. Install the new package version.
cd /path/to/lmcache-hcu
PYTORCH_ROCM_ARCH="{your_rocm_arch}" \
TORCH_DONT_CHECK_COMPILER_ABI=1 \
CXX=hipcc \
BUILD_WITH_HIP=1 \
python3 -m pip install --no-build-isolation -e .
```

## License and Attribution

This repository is based on LMCache and is licensed under the Apache License, Version 2.0.

Original copyright, license, and attribution notices from the upstream LMCache project are retained.

Portions of this repository have been modified by Hygon Information Technology Co., Ltd. for HCU enablement and compatibility changes.

Copyright 2026 Hygon Information Technology Co., Ltd.

See [LICENSE](LICENSE) for the full license text and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party attribution details.
