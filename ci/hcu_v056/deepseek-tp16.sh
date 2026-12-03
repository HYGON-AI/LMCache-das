#!/usr/bin/env bash
# One invocation per rank in an isolated two-node allocation, network private to that job.
set -euo pipefail
: "${RANK0_IP:?}" "${RANK1_IP:?}" "${NODE_RANK:?}" "${MODEL_PATH:?}" "${CI_REPORT_DIR:?}"
[[ "$RANK0_IP" != "$RANK1_IP" && "$NODE_RANK" =~ ^[01]$ ]]
[[ -f "$MODEL_PATH/config.json" ]]
python -I -c 'import ipaddress,sys,torch; [ipaddress.IPv4Address(x) for x in sys.argv[1:]]; assert torch.version.hip and torch.cuda.device_count()==8' "$RANK0_IP" "$RANK1_IP"
export NCCL_GRAPH_MIXING_SUPPORT=1 PYTHONHASHSEED=0 VLLM_LOGGING_LEVEL=INFO LMCACHE_LOG_LEVEL=INFO
unset LMCACHE_CONFIG_FILE
headless=()
export VLLM_HOST_IP="$RANK0_IP"
if [[ "$NODE_RANK" == 1 ]]; then export VLLM_HOST_IP="$RANK1_IP"; headless=(--headless); fi
mkdir -p "$CI_REPORT_DIR"
lmcache server --transport zmq --host "$VLLM_HOST_IP" --port 15555 --http-host 127.0.0.1 --http-port 18080 \
    --l1-size-gb 20 --eviction-policy LRU >"$CI_REPORT_DIR/mp-rank$NODE_RANK.log" 2>&1 &
mp=$!
trap 'kill "$mp" 2>/dev/null || true; wait "$mp" 2>/dev/null || true' EXIT
config="$(python -I -c 'import json,sys; print(json.dumps({"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_connector_module_path":"lmcache.integration.vllm.lmcache_mp_connector","kv_connector_extra_config":{"lmcache.mp.server_urls":",".join("tcp://"+ip+":15555" for ip in sys.argv[1:])}}))' "$RANK0_IP" "$RANK1_IP")"
python -I -c 'from vllm.entrypoints.cli.main import main; main()' serve "$MODEL_PATH" \
  --served-model-name DeepSeek-R1-0528-Channel-INT8-w8a8 --trust-remote-code --tensor-parallel-size 16 \
  --pipeline-parallel-size 1 --distributed-executor-backend mp --nnodes 2 --node-rank "$NODE_RANK" \
  --master-addr "$RANK0_IP" --master-port 29521 "${headless[@]}" --dtype bfloat16 --attention-backend FLASHMLA \
  --moe-backend aiter --kv-cache-dtype fp8_e5m2 --block-size 64 --gpu-memory-utilization 0.85 \
  --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 1 --no-enable-prefix-caching \
  --reasoning-parser deepseek_r1 --kv-transfer-config "$config" --port 8000
