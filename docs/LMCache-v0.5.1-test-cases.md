# LMCache v0.5.1 Test Cases on HCU

Use these launch configurations with LMCache v0.5.1, LMCache-das `v0.5.1_dev`, and vLLM 0.21.0. Jump to [Qwen3-8B](#qwen3-8b), [DeepSeek-R1](#deepseek-r1-0528-channel-int8-w8a8), [GLM-5.1](#glm-51-channel-int4-w4a8), or [GLM-5.2](#glm-52-channel-int4-w4a8).

## Before You Start

- Prepare the model weights and follow the [build instructions](../README.md#build) to install LMCache and its HCU extension inside the container. Check that both `lmcache` and `vllm` are on your PATH.
- The examples mount model weights under `/models`. Adjust `MODEL` to match your directory structure. Use the same writable working directory in every terminal so the commands can find the YAML files and write logs.
- Run one case at a time. In multi-process (MP) mode, start the LMCache server first, then start vLLM in a second terminal. Stop both services and open fresh shells before switching cases to avoid port conflicts and stale environment variables.
- Choose a cache path with enough free space.
- For two-node deployments, check connectivity and set the IP addresses and node ranks on both hosts.

## Container Setup

The original tests used the following vLLM HCU image. You need access to the registry. Run the Docker commands from the LMCache repository root on the host. Replace `/path/to/models` with the host directory containing your models.

```bash
docker pull harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.21.0-ubuntu22.04-dtk2604-py3.10-sf_b075
```

```bash
docker run -itd --name lmcache_v051 \
  --privileged \
  --shm-size=64G \
  --device=/dev/kfd \
  --device=/dev/dri \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --ulimit memlock=-1:-1 \
  --ipc=host \
  --network host \
  --group-add video \
  -v /usr/local/hyhal:/usr/local/hyhal:ro \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v /path/to/models:/models:ro \
  -v "$PWD:/workspace/LMCache" \
  -w /workspace/LMCache \
harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.21.0-ubuntu22.04-dtk2604-py3.10-sf_b075 /bin/bash
```

Open a shell with `docker exec -it lmcache_v051 bash` for each terminal below. Complete the installation inside the container before running the examples.

## Qwen3-8B

### In-process Mode

#### CPU Backend

**1. Configure LMCache**

Create `lmcache_cpu.yaml` in the working directory.

```yaml
chunk_size: 256

local_cpu: true
max_local_cpu_size: 32
```

**2. Start vLLM**

```bash
MODEL=/models/Qwen3-8B

export HIP_VISIBLE_DEVICES=0
export PYTHONHASHSEED=0
export VLLM_HCU_USE_CUSTOM_FLASH_ATTN=1
export LMCACHE_CONFIG_FILE="$PWD/lmcache_cpu.yaml"

set -o pipefail

vllm serve "$MODEL" \
    --served-model-name Qwen3-8B \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    --no-enable-prefix-caching \
    --disable-cascade-attn \
    --seed 0 \
    --kv-transfer-config \
    '{"kv_connector":"LMCacheHcuConnectorV1Dynamic","kv_role":"kv_both","kv_connector_module_path":"lmcache_hcu.integration.vllm.lmcache_hcu_connector_v1"}' \
    --port 8000 \
    2>&1 | tee "qwen3_inprocess_cpu.log"
```

#### CPU + Disk Backend

**1. Configure LMCache**

Create a dedicated disk cache directory before starting the service.

```bash
mkdir -p /tmp/lmcache_qwen3_disk
```

Create `lmcache_localdisk.yaml` in the working directory.

```yaml
chunk_size: 256

local_cpu: true
max_local_cpu_size: 32

local_disk: "file:///tmp/lmcache_qwen3_disk"
max_local_disk_size: 5
```

For multi-GPU in-process CPU + Disk tests, LMCache v0.5.1 can use separate disks, separate directories on one disk, or a shared directory.

**2. Start vLLM**

```bash
MODEL=/models/Qwen3-8B

export HIP_VISIBLE_DEVICES=0
export PYTHONHASHSEED=0
export VLLM_HCU_USE_CUSTOM_FLASH_ATTN=1
export LMCACHE_CONFIG_FILE="$PWD/lmcache_localdisk.yaml"

set -o pipefail

vllm serve "$MODEL" \
    --served-model-name Qwen3-8B \
    --tensor-parallel-size 1 \
    --pipeline-parallel-size 1 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    --no-enable-prefix-caching \
    --disable-cascade-attn \
    --seed 0 \
    --kv-transfer-config \
    '{"kv_connector":"LMCacheHcuConnectorV1Dynamic","kv_role":"kv_both","kv_connector_module_path":"lmcache_hcu.integration.vllm.lmcache_hcu_connector_v1"}' \
    --port 8000 \
    2>&1 | tee "qwen3_inprocess_disk.log"
```

### Multi-process (MP) Mode

#### Classic + CPU Backend

**1. Start the LMCache MP server**

Terminal 1

```bash
export PYTHONHASHSEED=0
export HIP_VISIBLE_DEVICES=0

unset LMCACHE_CONFIG_FILE

set -o pipefail

lmcache server \
    --host 127.0.0.1 \
    --port 6556 \
    --http-host 127.0.0.1 \
    --http-port 8081 \
    --max-workers 8 \
    --l1-size-gb 32 \
    --eviction-policy LRU \
    --chunk-size 256 \
    2>&1 | tee "qwen3_mp_classic_cpu_server.log"
```

**2. Start vLLM for Qwen3-8B**

Terminal 2 · Classic KV cache layout

```bash
MODEL=/models/Qwen3-8B

export HIP_VISIBLE_DEVICES=0
export PYTHONHASHSEED=0

export VLLM_HCU_USE_CUSTOM_FLASH_ATTN=0
export VLLM_HCU_USE_FLASH_ATTN=1

unset VLLM_HCU_USE_FLASH_ATTN_UNIFIED
unset LMCACHE_HCU_ASYMMETRIC
unset LMCACHE_CONFIG_FILE
unset VLLM_KV_CACHE_LAYOUT
unset LMCACHE_FORCE_SKIP_SAVE

set -o pipefail

vllm serve "$MODEL" \
    --served-model-name Qwen3-8B \
    --tensor-parallel-size 1 \
    --attention-backend FLASH_ATTN \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    --no-enable-prefix-caching \
    --disable-hybrid-kv-cache-manager \
    --disable-cascade-attn \
    --seed 0 \
    --kv-transfer-config \
    '{"kv_connector":"LMCacheHcuMPConnector","kv_role":"kv_both","kv_connector_module_path":"lmcache_hcu.integration.vllm.lmcache_hcu_mp_connector","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":6556}}' \
    --port 8000 \
    2>&1 | tee "qwen3_mp_classic_cpu_vllm.log"
```

#### Classic + CPU + Disk Backend

**1. Start the LMCache MP server with CPU and disk caching**

Terminal 1

```bash
DISK="/tmp/lmcache_qwen3_tp1_general_fs"

mkdir -p "$DISK"

export PYTHONHASHSEED=0
export HIP_VISIBLE_DEVICES=0

unset LMCACHE_CONFIG_FILE

set -o pipefail

lmcache server \
    --host 127.0.0.1 \
    --port 6556 \
    --http-host 127.0.0.1 \
    --http-port 8081 \
    --max-workers 8 \
    --l1-size-gb 32 \
    --eviction-policy LRU \
    --chunk-size 256 \
    --l2-adapter "{\"type\":\"fs\",\"base_path\":\"$DISK\"}" \
    2>&1 | tee "qwen3_mp_classic_disk_server.log"
```

Compared with the **Qwen3-8B Classic + CPU Backend** case, the following option enables filesystem storage.

```bash
--l2-adapter "{\"type\":\"fs\",\"base_path\":\"$DISK\"}"
```

Keep the model parameters, connector, attention backend, tensor parallel size, and chunk size unchanged.

**2. Start vLLM**

Terminal 2 · Classic KV cache layout

```bash
MODEL=/models/Qwen3-8B

export HIP_VISIBLE_DEVICES=0
export PYTHONHASHSEED=0

export VLLM_HCU_USE_CUSTOM_FLASH_ATTN=0
export VLLM_HCU_USE_FLASH_ATTN=1

unset VLLM_HCU_USE_FLASH_ATTN_UNIFIED
unset LMCACHE_HCU_ASYMMETRIC
unset LMCACHE_CONFIG_FILE
unset VLLM_KV_CACHE_LAYOUT
unset LMCACHE_FORCE_SKIP_SAVE

set -o pipefail

vllm serve "$MODEL" \
    --served-model-name Qwen3-8B \
    --tensor-parallel-size 1 \
    --attention-backend FLASH_ATTN \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    --no-enable-prefix-caching \
    --disable-hybrid-kv-cache-manager \
    --disable-cascade-attn \
    --seed 0 \
    --kv-transfer-config \
    '{"kv_connector":"LMCacheHcuMPConnector","kv_role":"kv_both","kv_connector_module_path":"lmcache_hcu.integration.vllm.lmcache_hcu_mp_connector","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":6556}}' \
    --port 8000 \
    2>&1 | tee "qwen3_mp_classic_disk_vllm.log"
```

#### Custom + CPU Backend

**1. Start the LMCache MP server with two visible GPUs**

Terminal 1

```bash
export PYTHONHASHSEED=0
export HIP_VISIBLE_DEVICES=0

unset LMCACHE_CONFIG_FILE

set -o pipefail

lmcache server \
    --host 127.0.0.1 \
    --port 6556 \
    --http-host 127.0.0.1 \
    --http-port 8081 \
    --max-workers 8 \
    --l1-size-gb 32 \
    --eviction-policy LRU \
    --chunk-size 256 \
    2>&1 | tee "qwen3_mp_custom_cpu_server.log"
```

**2. Start vLLM**

Terminal 2

```bash
MODEL=/models/Qwen3-8B

export HIP_VISIBLE_DEVICES=0
export PYTHONHASHSEED=0

export VLLM_HCU_USE_CUSTOM_FLASH_ATTN=1

unset VLLM_HCU_USE_FLASH_ATTN
unset VLLM_HCU_USE_FLASH_ATTN_UNIFIED
unset LMCACHE_CONFIG_FILE
unset LMCACHE_HCU_ASYMMETRIC
unset VLLM_KV_CACHE_LAYOUT
unset LMCACHE_FORCE_SKIP_SAVE

set -o pipefail

vllm serve "$MODEL" \
    --served-model-name Qwen3-8B \
    --tensor-parallel-size 1 \
    --attention-backend FLASH_ATTN \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    --no-enable-prefix-caching \
    --disable-hybrid-kv-cache-manager \
    --disable-cascade-attn \
    --seed 0 \
    --kv-transfer-config \
    '{"kv_connector":"LMCacheHcuMPConnector","kv_role":"kv_both","kv_connector_module_path":"lmcache_hcu.integration.vllm.lmcache_hcu_mp_connector","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":6556}}' \
    --port 8000 \
    2>&1 | tee "qwen3_mp_custom_cpu_vllm.log"
```

#### Custom + CPU + Disk Backend

**1. Start the LMCache MP server with two visible GPU**

```bash
DISK="/tmp/lmcache_qwen3_asym_general_fs"

mkdir -p "$DISK"

export PYTHONHASHSEED=0
export HIP_VISIBLE_DEVICES=0

unset LMCACHE_CONFIG_FILE

set -o pipefail

lmcache server \
    --host 127.0.0.1 \
    --port 6556 \
    --http-host 127.0.0.1 \
    --http-port 8081 \
    --max-workers 8 \
    --l1-size-gb 32 \
    --eviction-policy LRU \
    --chunk-size 256 \
    --l2-adapter "{\"type\":\"fs\",\"base_path\":\"$DISK\"}" \
    2>&1 | tee "qwen3_mp_custom_disk_server.log"
```

**2. Start vLLM**

In terminal 2, reuse the model settings from **Qwen3-8B Custom + CPU Backend**.

```bash
MODEL=/models/Qwen3-8B

export HIP_VISIBLE_DEVICES=0
export PYTHONHASHSEED=0
export VLLM_HCU_USE_CUSTOM_FLASH_ATTN=1

unset VLLM_HCU_USE_FLASH_ATTN
unset VLLM_HCU_USE_FLASH_ATTN_UNIFIED
unset LMCACHE_CONFIG_FILE
unset LMCACHE_HCU_ASYMMETRIC
unset VLLM_KV_CACHE_LAYOUT
unset LMCACHE_FORCE_SKIP_SAVE

set -o pipefail

vllm serve "$MODEL" \
    --served-model-name Qwen3-8B \
    --tensor-parallel-size 1 \
    --attention-backend FLASH_ATTN \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    --no-enable-prefix-caching \
    --disable-hybrid-kv-cache-manager \
    --disable-cascade-attn \
    --seed 0 \
    --kv-transfer-config \
    '{"kv_connector":"LMCacheHcuMPConnector","kv_role":"kv_both","kv_connector_module_path":"lmcache_hcu.integration.vllm.lmcache_hcu_mp_connector","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":6556}}' \
    --port 8000 \
    2>&1 | tee "qwen3_mp_custom_disk_vllm.log"
```

## DeepSeek-R1-0528-Channel-INT8-w8a8

### Multi-process (MP) Mode

#### CPU Backend

**1. Start one LMCache MP server per node with automatic KV cache dtype (BF16)**

Each node uses eight GPUs. Set these variables in every new terminal on both nodes. Replace the example addresses with your node IPs. Use the same `MASTER_IP` and `WORKER_IP` on both nodes. Rank 0 runs the vLLM API server and rank 1 runs in headless mode.

```bash
export MASTER_IP=192.0.2.10
export WORKER_IP=192.0.2.11
export NODE_RANK=0  # Set to 1 on the worker node
```

Run the following commands on both nodes.

```bash
case "$NODE_RANK" in
    0) NODE_IP="$MASTER_IP" ;;
    1) NODE_IP="$WORKER_IP" ;;
    *) echo "Invalid NODE_RANK"; exit 1 ;;
esac

export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONHASHSEED=0

set -o pipefail

lmcache server \
    --host "$NODE_IP" \
    --port 15555 \
    --http-host 127.0.0.1 \
    --http-port 18080 \
    --max-workers 8 \
    --l1-size-gb 32 \
    --eviction-policy LRU \
    --chunk-size 256 \
    2>&1 | tee "deepseek_bf16_mp_cpu_server_rank${NODE_RANK}.log"
```

**2. Start vLLM on both nodes**

Open a new terminal on each node, set the IP addresses and rank as above, and run the following commands.

```bash
MODEL=/models/DeepSeek-R1-0528-Channel-INT8-w8a8

case "$NODE_RANK" in
    0)
        export VLLM_HOST_IP="$MASTER_IP"
        HEADLESS=()
        ;;
    1)
        export VLLM_HOST_IP="$WORKER_IP"
        HEADLESS=(--headless)
        ;;
    *) echo "Invalid NODE_RANK"; exit 1 ;;
esac

export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONHASHSEED=0
export NCCL_GRAPH_MIXING_SUPPORT=1

unset LMCACHE_CONFIG_FILE

set -o pipefail

vllm serve "$MODEL" \
    --served-model-name DeepSeek-R1-0528-Channel-INT8-w8a8 \
    --trust-remote-code \
    --quantization slimquant_marlin \
    --tensor-parallel-size 16 \
    --pipeline-parallel-size 1 \
    --distributed-executor-backend mp \
    --nnodes 2 \
    --node-rank "$NODE_RANK" \
    --master-addr "$MASTER_IP" \
    --master-port 29521 \
    "${HEADLESS[@]}" \
    --dtype bfloat16 \
    --attention-backend FLASHMLA \
    --kv-cache-dtype auto \
    --block-size 64 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 1 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --enforce-eager \
    --reasoning-parser deepseek_r1 \
    --seed 0 \
    --kv-transfer-config \
    "{\"kv_connector\":\"LMCacheHcuMPConnector\",\"kv_role\":\"kv_both\",\"kv_connector_module_path\":\"lmcache_hcu.integration.vllm.lmcache_hcu_mp_connector\",\"kv_connector_extra_config\":{\"lmcache.mp.server_urls\":\"tcp://${MASTER_IP}:15555,tcp://${WORKER_IP}:15555\"}}" \
    --port 8000 \
    2>&1 | tee "deepseek_bf16_mp_cpu_vllm_rank${NODE_RANK}.log"
```

With `--kv-cache-dtype auto`, vLLM allocated BF16 KV caches in the original test.

#### CPU + Disk Backend

**1. Start LMCache on both nodes**

In terminal 1 on each node, set the IP addresses and rank as in the CPU case, then run the following commands.

```bash
case "$NODE_RANK" in
    0) NODE_IP="$MASTER_IP" ;;
    1) NODE_IP="$WORKER_IP" ;;
    *) echo "Invalid NODE_RANK"; exit 1 ;;
esac

DISK="/tmp/lmcache_deepseek_r1_0528_int8_bf16_fs_rank${NODE_RANK}"

mkdir -p "$DISK"

export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONHASHSEED=0

unset LMCACHE_CONFIG_FILE

set -o pipefail

lmcache server \
    --host "$NODE_IP" \
    --port 15555 \
    --http-host 127.0.0.1 \
    --http-port 18080 \
    --max-workers 8 \
    --l1-size-gb 32 \
    --eviction-policy LRU \
    --chunk-size 256 \
    --l2-adapter "{\"type\":\"fs\",\"base_path\":\"$DISK\"}" \
    2>&1 | tee "deepseek_bf16_mp_disk_server_rank${NODE_RANK}.log"
```

The following option adds filesystem storage to the CPU configuration.

```bash
--l2-adapter "{\"type\":\"fs\",\"base_path\":\"$DISK\"}"
```

**2. Start vLLM on both nodes**

Open terminal 2 on each node, set the IP addresses and rank, and run the following commands.

The vLLM configuration matches the CPU case. Only the log file name changes.

```bash
MODEL=/models/DeepSeek-R1-0528-Channel-INT8-w8a8

case "$NODE_RANK" in
    0)
        export VLLM_HOST_IP="$MASTER_IP"
        HEADLESS=()
        ;;
    1)
        export VLLM_HOST_IP="$WORKER_IP"
        HEADLESS=(--headless)
        ;;
    *) echo "Invalid NODE_RANK"; exit 1 ;;
esac

export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONHASHSEED=0
export NCCL_GRAPH_MIXING_SUPPORT=1

unset LMCACHE_CONFIG_FILE

set -o pipefail

vllm serve "$MODEL" \
    --served-model-name DeepSeek-R1-0528-Channel-INT8-w8a8 \
    --trust-remote-code \
    --quantization slimquant_marlin \
    --tensor-parallel-size 16 \
    --pipeline-parallel-size 1 \
    --distributed-executor-backend mp \
    --nnodes 2 \
    --node-rank "$NODE_RANK" \
    --master-addr "$MASTER_IP" \
    --master-port 29521 \
    "${HEADLESS[@]}" \
    --dtype bfloat16 \
    --attention-backend FLASHMLA \
    --kv-cache-dtype auto \
    --block-size 64 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 1 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --enforce-eager \
    --reasoning-parser deepseek_r1 \
    --seed 0 \
    --kv-transfer-config \
    "{\"kv_connector\":\"LMCacheHcuMPConnector\",\"kv_role\":\"kv_both\",\"kv_connector_module_path\":\"lmcache_hcu.integration.vllm.lmcache_hcu_mp_connector\",\"kv_connector_extra_config\":{\"lmcache.mp.server_urls\":\"tcp://${MASTER_IP}:15555,tcp://${WORKER_IP}:15555\"}}" \
    --port 8000 \
    2>&1 | tee "deepseek_bf16_mp_disk_vllm_rank${NODE_RANK}.log"
```

## GLM-5.1-Channel-INT4-w4a8

### Multi-process (MP) Mode

#### CPU Backend

**1. Start the LMCache MP server**

Terminal 1

```bash
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONHASHSEED=0

set -o pipefail

lmcache server \
    --host 127.0.0.1 \
    --port 6556 \
    --http-host 127.0.0.1 \
    --http-port 8081 \
    --max-workers 8 \
    --l1-size-gb 32 \
    --eviction-policy LRU \
    --chunk-size 1024 \
    2>&1 | tee "glm51_int4_mp_cpu_server.log"
```

**2. Start vLLM**

Terminal 2

```bash
MODEL=/models/GLM-5.1-Channel-INT4-w4a8

export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONHASHSEED=0
export LMSLIM_USE_GLOBAL_MOE_CACHE=1

unset LMCACHE_CONFIG_FILE
unset VLLM_HCU_USE_CUSTOM_FLASH_ATTN
unset VLLM_HCU_USE_FLASH_ATTN
unset VLLM_HCU_USE_FLASH_ATTN_UNIFIED

set -o pipefail

vllm serve "$MODEL" \
    --served-model-name GLM-5.1-Channel-INT4-w4a8 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --attention-backend FLASHMLA_SPARSE \
    --kv-cache-dtype fp8_ds_mla \
    --block-size 64 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 1 \
    --no-enable-prefix-caching \
    --no-disable-hybrid-kv-cache-manager \
    --no-async-scheduling \
    --enforce-eager \
    --seed 0 \
    --kv-transfer-config \
    '{"kv_connector":"LMCacheHcuMPConnector","kv_role":"kv_both","kv_connector_module_path":"lmcache_hcu.integration.vllm.lmcache_hcu_mp_connector","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":6556}}' \
    --port 8000 \
    2>&1 | tee "glm51_int4_mp_cpu_vllm.log"
```

#### CPU + Disk Backend

**1. Start the LMCache MP server with CPU and disk caching**

Terminal 1

```bash
DISK="/tmp/lmcache_glm51_int4_tp8_fs"

mkdir -p "$DISK"

export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONHASHSEED=0

set -o pipefail

lmcache server \
    --host 127.0.0.1 \
    --port 6556 \
    --http-host 127.0.0.1 \
    --http-port 8081 \
    --max-workers 8 \
    --l1-size-gb 32 \
    --eviction-policy LRU \
    --chunk-size 1024 \
    --l2-adapter "{\"type\":\"fs\",\"base_path\":\"$DISK\"}" \
    2>&1 | tee "glm51_int4_mp_disk_server.log"
```

Check that the disk cache directory is empty before the first cold request. If it contains cache files, choose a new directory.

The following option adds disk storage to the CPU case.

```bash
--l2-adapter "{\"type\":\"fs\",\"base_path\":\"$DISK\"}"
```

**2. Start vLLM for GLM-5.1**

Terminal 2

```bash
MODEL=/models/GLM-5.1-Channel-INT4-w4a8

export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONHASHSEED=0
export LMSLIM_USE_GLOBAL_MOE_CACHE=1

unset LMCACHE_CONFIG_FILE
unset VLLM_HCU_USE_CUSTOM_FLASH_ATTN
unset VLLM_HCU_USE_FLASH_ATTN
unset VLLM_HCU_USE_FLASH_ATTN_UNIFIED

set -o pipefail

vllm serve "$MODEL" \
    --served-model-name GLM-5.1-Channel-INT4-w4a8 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --attention-backend FLASHMLA_SPARSE \
    --kv-cache-dtype fp8_ds_mla \
    --block-size 64 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 1 \
    --no-enable-prefix-caching \
    --no-disable-hybrid-kv-cache-manager \
    --no-async-scheduling \
    --enforce-eager \
    --seed 0 \
    --kv-transfer-config \
    '{"kv_connector":"LMCacheHcuMPConnector","kv_role":"kv_both","kv_connector_module_path":"lmcache_hcu.integration.vllm.lmcache_hcu_mp_connector","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":6556}}' \
    --port 8000 \
    2>&1 | tee "glm51_int4_mp_disk_vllm.log"
```

Use the same model settings as in the CPU case.

## GLM-5.2-Channel-INT4-w4a8

### In-process Mode

#### CPU Backend

**1. Configure LMCache with `use_gpu_connector_v3: true`**

Create a separate file named `lmcache_glm52_int4_cpu_v3.yaml`.

Run the following commands in the container.

```bash
cat > "lmcache_glm52_int4_cpu_v3.yaml" <<'EOF'
chunk_size: 256

local_cpu: true
max_local_cpu_size: 32

save_unfull_chunk: false
use_layerwise: false
use_gpu_connector_v3: true
EOF
```

**2. Start vLLM**

```bash
MODEL=/models/GLM-5.2-Channel-INT4-w4a8

export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONHASHSEED=0
export LMSLIM_USE_GLOBAL_MOE_CACHE=1

export LMCACHE_CONFIG_FILE="$PWD/lmcache_glm52_int4_cpu_v3.yaml"

unset VLLM_HCU_USE_CUSTOM_FLASH_ATTN
unset VLLM_HCU_USE_FLASH_ATTN
unset VLLM_HCU_USE_FLASH_ATTN_UNIFIED
unset LMCACHE_HCU_ASYMMETRIC
unset LMCACHE_FORCE_SKIP_SAVE

set -o pipefail

vllm serve "$MODEL" \
    --served-model-name GLM-5.2-Channel-INT4-w4a8 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --attention-backend FLASHMLA_SPARSE \
    --kv-cache-dtype fp8_ds_mla \
    --block-size 64 \
    --gpu-memory-utilization 0.92 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 1 \
    --no-enable-prefix-caching \
    --disable-hybrid-kv-cache-manager \
    --no-async-scheduling \
    --enforce-eager \
    --seed 0 \
    --kv-transfer-config \
    '{"kv_connector":"LMCacheHcuConnectorV1Dynamic","kv_role":"kv_both","kv_connector_module_path":"lmcache_hcu.integration.vllm.lmcache_hcu_connector_v1"}' \
    --moe-backend aiter --host 127.0.0.1 --port 18552 \
    2>&1 | tee "glm52_int4_inprocess_cpu_vllm.log"
```

#### CPU + Disk Backend

**1. Configure LMCache with `use_gpu_connector_v3: true`**

Create `lmcache_glm52_int4_disk_v3.yaml` in the working directory.

```yaml
chunk_size: 256

local_cpu: true
max_local_cpu_size: 32

save_unfull_chunk: false
use_layerwise: false
use_gpu_connector_v3: true

local_disk: file:///tmp/glm52_disk_1797315025911_das
max_local_disk_size: 2
```

**2. Start vLLM**

```bash
MODEL=/models/GLM-5.2-Channel-INT4-w4a8

mkdir -p /tmp/glm52_disk_1797315025911_das

export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONHASHSEED=0
export LMSLIM_USE_GLOBAL_MOE_CACHE=1

export LMCACHE_CONFIG_FILE="$PWD/lmcache_glm52_int4_disk_v3.yaml"

unset VLLM_HCU_USE_CUSTOM_FLASH_ATTN
unset VLLM_HCU_USE_FLASH_ATTN
unset VLLM_HCU_USE_FLASH_ATTN_UNIFIED
unset LMCACHE_HCU_ASYMMETRIC
unset LMCACHE_FORCE_SKIP_SAVE

set -o pipefail

vllm serve "$MODEL" \
    --served-model-name GLM-5.2-Channel-INT4-w4a8 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --attention-backend FLASHMLA_SPARSE \
    --kv-cache-dtype fp8_ds_mla \
    --block-size 64 \
    --gpu-memory-utilization 0.92 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 1 \
    --no-enable-prefix-caching \
    --disable-hybrid-kv-cache-manager \
    --no-async-scheduling \
    --enforce-eager \
    --seed 0 \
    --kv-transfer-config \
    '{"kv_connector":"LMCacheHcuConnectorV1Dynamic","kv_role":"kv_both","kv_connector_module_path":"lmcache_hcu.integration.vllm.lmcache_hcu_connector_v1"}' \
    --moe-backend aiter --host 127.0.0.1 --port 18552 \
    2>&1 | tee "glm52_int4_inprocess_disk_vllm.log"
```

### Multi-process (MP) Mode

#### CPU Backend

**1. Start the LMCache MP server**

Terminal 1

```bash
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONHASHSEED=0

set -o pipefail

lmcache server \
    --host 127.0.0.1 \
    --port 6556 \
    --http-host 127.0.0.1 \
    --http-port 8081 \
    --max-workers 8 \
    --l1-size-gb 32 \
    --eviction-policy LRU \
    --chunk-size 1024 \
    2>&1 | tee "glm52_int4_mp_cpu_server.log"
```

**2. Start vLLM**

Terminal 2

```bash
MODEL=/models/GLM-5.2-Channel-INT4-w4a8

export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONHASHSEED=0
export LMSLIM_USE_GLOBAL_MOE_CACHE=1

unset LMCACHE_CONFIG_FILE VLLM_KV_CACHE_LAYOUT

unset VLLM_HCU_USE_CUSTOM_FLASH_ATTN
unset VLLM_HCU_USE_FLASH_ATTN
unset VLLM_HCU_USE_FLASH_ATTN_UNIFIED
unset LMCACHE_HCU_ASYMMETRIC
unset LMCACHE_FORCE_SKIP_SAVE

set -o pipefail

vllm serve "$MODEL" \
    --served-model-name GLM-5.2-Channel-INT4-w4a8 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --attention-backend FLASHMLA_SPARSE \
    --kv-cache-dtype fp8_ds_mla \
    --block-size 64 \
    --gpu-memory-utilization 0.92 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 1 \
    --no-enable-prefix-caching \
    --no-disable-hybrid-kv-cache-manager \
    --no-async-scheduling \
    --enforce-eager \
    --seed 0 \
    --kv-transfer-config \
    '{"kv_connector":"LMCacheHcuMPConnector","kv_role":"kv_both","kv_connector_module_path":"lmcache_hcu.integration.vllm.lmcache_hcu_mp_connector","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":6556}}' \
    --moe-backend aiter --host 127.0.0.1 --port 18552 \
    2>&1 | tee "glm52_int4_mp_cpu_vllm.log"
```

#### CPU + Disk Backend

**1. Start the LMCache MP server with CPU and disk caching**

Terminal 1

```bash
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONHASHSEED=0

DISK=$(mktemp -d /tmp/lmcache_glm52_fs.XXXXXX)

set -o pipefail

lmcache server \
    --host 127.0.0.1 \
    --port 6556 \
    --http-host 127.0.0.1 \
    --http-port 8081 \
    --max-workers 8 \
    --l1-size-gb 32 \
    --eviction-policy LRU \
    --chunk-size 1024 \
    --l2-adapter "{\"type\":\"fs\",\"base_path\":\"$DISK\"}" \
    2>&1 | tee "glm52_int4_mp_disk_server.log"
```

**2. Start vLLM for GLM-5.2**

Terminal 2

```bash
MODEL=/models/GLM-5.2-Channel-INT4-w4a8

export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONHASHSEED=0
export LMSLIM_USE_GLOBAL_MOE_CACHE=1

unset LMCACHE_CONFIG_FILE VLLM_KV_CACHE_LAYOUT

unset VLLM_HCU_USE_CUSTOM_FLASH_ATTN
unset VLLM_HCU_USE_FLASH_ATTN
unset VLLM_HCU_USE_FLASH_ATTN_UNIFIED
unset LMCACHE_HCU_ASYMMETRIC
unset LMCACHE_FORCE_SKIP_SAVE

set -o pipefail

vllm serve "$MODEL" \
    --served-model-name GLM-5.2-Channel-INT4-w4a8 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --attention-backend FLASHMLA_SPARSE \
    --kv-cache-dtype fp8_ds_mla \
    --block-size 64 \
    --gpu-memory-utilization 0.92 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 1 \
    --no-enable-prefix-caching \
    --no-disable-hybrid-kv-cache-manager \
    --no-async-scheduling \
    --enforce-eager \
    --seed 0 \
    --kv-transfer-config \
    '{"kv_connector":"LMCacheHcuMPConnector","kv_role":"kv_both","kv_connector_module_path":"lmcache_hcu.integration.vllm.lmcache_hcu_mp_connector","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":6556}}' \
    --moe-backend aiter --host 127.0.0.1 --port 18552 \
    2>&1 | tee "glm52_int4_mp_disk_vllm.log"
```
