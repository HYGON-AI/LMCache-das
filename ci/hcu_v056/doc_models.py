"""Developer model commands, Feishu LMCache v0.5.6 revision 241 (single node)."""
import contextlib
import json
import os
import shutil
import subprocess
from pathlib import Path
import sys
import tempfile
from urllib.request import build_opener, ProxyHandler, Request

import pytest
import runpy

_shared = runpy.run_path(str(Path(__file__).with_name("test_qwen_mp.py")))
service, wait_until = _shared["service"], _shared["wait_until"]


CASES = {
    "qwen-cpu": ("Qwen3-8B", 2, 8000, 0),
    "qwen-disk": ("Qwen3-8B", 2, 8000, 0),
    "qwen-mp": ("Qwen3-8B", 8, 20013, 5555),
    "glm-cpu": ("GLM-5.1-Channel-INT4-w4a8", 8, 8000, 6555),
    "glm-fs": ("GLM-5.1-Channel-INT4-w4a8", 8, 8000, 6556),
    "q35-small": ("Qwen3.5-0.8B", 1, 8011, 15556),
    "q35-moe": ("Qwen3.5-35B-A3B", 2, 8012, 15557),
}


def disk_parent():
    # A bind mount from the same filesystem is not detected by os.path.ismount.
    # ARC may instead allocate a separate local work volume below RUNNER_TEMP.
    for candidate in ("/local_disk", os.environ.get("RUNNER_TEMP")):
        if not candidate or not Path(candidate).is_dir():
            continue
        path = Path(candidate).resolve()
        fs = subprocess.run(["findmnt", "-J", "-T", str(path), "-o", "TARGET,FSTYPE,VFS-OPTIONS"],
                            capture_output=True, text=True, check=True)
        volume = json.loads(fs.stdout)["filesystems"][0]
        if (volume["target"] != "/" and volume["fstype"] in {"xfs", "ext4"}
                and "rw" in volume["vfs-options"].split(",") and os.access(path, os.W_OK | os.X_OK)
                and shutil.disk_usage(path).free >= 10 * 1024**3):
            return path
    pytest.fail("disk case requires a non-root ext4/xfs volume with 10 GiB free at /local_disk or RUNNER_TEMP")


def test_documented_model():
    case = os.environ["HCU_SUITE"]
    name, tp, port, mp = CASES[case]
    assert tp == int(os.environ["TEST_TP"])
    model = Path(os.environ["MODEL_PATH"]).resolve(strict=True)
    assert model.name == name and (model / "config.json").is_file()
    out = Path(os.environ["CI_REPORT_DIR"])
    api = [sys.executable, "-I", "-c", "from vllm.entrypoints.cli.main import main; main()",
           "serve", str(model), "--served-model-name", name, "--host", "127.0.0.1",
           "--tensor-parallel-size", str(tp), "--port", str(port)]
    os.environ.update(PYTHONHASHSEED="0", LMCACHE_LOG_LEVEL="INFO", VLLM_LOGGING_LEVEL="INFO")
    os.environ.pop("LMCACHE_CONFIG_FILE", None)
    http = build_opener(ProxyHandler({}))
    with contextlib.ExitStack() as stack:
        procs = []
        if case in ("qwen-disk", "glm-fs"):
            disk = stack.enter_context(tempfile.TemporaryDirectory(prefix="lmcache-", dir=disk_parent()))
        cfg = out / "lmcache.yaml"
        if not mp or case.startswith("glm"):
            yaml = "chunk_size: 256\nlocal_cpu: true\nmax_local_cpu_size: 32\n"
            if case == "qwen-disk":
                yaml += f'local_disk: "file://{disk}"\nlocal_disk_path_sharding: by_gpu\nmax_local_disk_size: 5\nextra_config:\n  use_odirect: true\n'
            cfg.write_text(yaml)
        if not mp:
            conn = {"kv_connector": "LMCacheConnectorV1Dynamic", "kv_role": "kv_both",
                    "kv_connector_module_path": "lmcache.integration.vllm.lmcache_connector_v1"}
            api += "--dtype float16 --pipeline-parallel-size 1 --gpu-memory-utilization 0.85 --max-model-len 4096 --no-enable-prefix-caching --disable-cascade-attn".split()
            os.environ["LMCACHE_CONFIG_FILE"] = str(cfg)
        else:
            server = [str(Path(sys.executable).parent / "lmcache"), "server", "--host", "127.0.0.1",
                      "--port", str(mp), "--eviction-policy", "LRU", "--l1-size-gb",
                      "32" if case.startswith("glm") else "20"]
            host = "127.0.0.1"
            api.append("--trust-remote-code")
            if case.startswith("glm"):
                server += "--max-workers 8 --chunk-size 256 --separate-object-groups".split()
                if case == "glm-fs":
                    server += ["--http-host", host, "--http-port", "8081", "--l2-adapter",
                               json.dumps({"type": "fs", "base_path": disk}),
                               "--l2-store-policy", "default", "--l2-prefetch-policy", "retain"]
                api += "--dtype bfloat16 --enable-expert-parallel --distributed-executor-backend mp --safetensors-load-strategy prefetch --attention-backend FLASHMLA_SPARSE --moe-backend aiter --all2all-backend allgather_reducescatter --kv-cache-dtype fp8_ds_mla --block-size 64 --gpu-memory-utilization 0.85 --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 1 --no-enable-prefix-caching --no-async-scheduling".split()
                os.environ["NCCL_GRAPH_MIXING_SUPPORT"] = "1"
            if case.startswith("q35"):
                small = case == "q35-small"
                server += ["--transport", "zmq", "--http-host", host, "--http-port", str(18081 if small else 18082),
                           "--chunk-size", str(576 if small else 1088), "--separate-object-groups"]
                host = "tcp://127.0.0.1"
                api += "--dtype bfloat16 --enable-prefix-caching --mamba-cache-mode align --max-model-len 4096 --max-num-seqs 1".split()
                api += ["--gpu-memory-utilization", "0.80" if small else "0.85",
                        "--max-num-batched-tokens", "1151" if small else "2175"]
                if not small:
                    os.environ.pop("VLLM_KV_CACHE_LAYOUT", None)
                    api += "--enable-expert-parallel --attention-backend FLASH_ATTN --moe-backend aiter".split()
            procs.append(stack.enter_context(service(server, out / "lmcache-server.log")))
            import socket
            def ready():
                with socket.create_connection(("127.0.0.1", mp), timeout=2):
                    return True
            wait_until(procs, ready, 300, "MP server not ready")
            if case.startswith("glm"):
                os.environ["LMCACHE_CONFIG_FILE"] = str(cfg)
            conn = {"kv_connector": "LMCacheMPConnector", "kv_role": "kv_both",
                    "kv_connector_module_path": "lmcache.integration.vllm.lmcache_mp_connector",
                    "kv_connector_extra_config": {"lmcache.mp.host": host, "lmcache.mp.port": mp}}
        api += ["--kv-transfer-config", json.dumps(conn)]
        procs.append(stack.enter_context(service(api, out / "vllm.log")))
        base = f"http://127.0.0.1:{port}/v1"
        def models():
            with http.open(base + "/models", timeout=5) as resp:
                return any(i["id"] == name for i in json.load(resp)["data"])
        wait_until(procs, models, 2700, "model did not become ready")
        body = json.dumps({"model": name, "prompt": "Explain how a cache works. " * 220, "max_tokens": 8,
                           "temperature": 0}).encode()
        for phase in ("first", "repeat"):
            req = Request(base + "/completions", body, {"Content-Type": "application/json"})
            with http.open(req, timeout=240) as resp:
                result = json.load(resp)
            assert result["choices"] and result["usage"]["completion_tokens"] > 0
            (out / (phase + ".json")).write_text(json.dumps(result["usage"]))
