"""Run only inference on the eight-HCU pod; never evaluate generated Python here."""
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import uuid

HERE = Path(__file__).parent
oc = runpy.run_path(str(HERE / "weekly_oc.py"))
shared = runpy.run_path(str(HERE / "test_qwen_mp.py"))


def mp_server():
    return [str(Path(sys.executable).parent / "lmcache"), "server", "--transport", "zmq",
            "--host", "127.0.0.1", "--port", "5555", "--http-host", "127.0.0.1",
            "--http-port", "18080", "--l1-size-gb", "20", "--eviction-policy", "LRU"]


def serve(model):
    connector = dict(kv_connector="LMCacheMPConnector", kv_role="kv_both",
                     kv_connector_module_path="lmcache.integration.vllm.lmcache_mp_connector",
                     kv_connector_extra_config={"lmcache.mp.host": "127.0.0.1", "lmcache.mp.port": 5555})
    return [sys.executable, "-I", "-c", "from vllm.entrypoints.cli.main import main; main()",
            "serve", str(model), "--served-model-name", oc["ALIAS"], "--host", "127.0.0.1",
            "--port", "20013", "--trust-remote-code", "--tensor-parallel-size", "8",
            "--attention-backend", "FLASHMLA", "--moe-backend", "aiter", "--kv-cache-dtype",
            "fp8_e4m3", "--no-enable-prefix-caching", "--enable-auto-tool-choice",
            "--dtype", "bfloat16", "--block-size", "64", "--gpu-memory-utilization", "0.85",
            "--distributed-executor-backend", "mp",
            "--tool-call-parser", "deepseek_v3", "--reasoning-parser", "deepseek_r1",
            "--max-model-len", "131072", "--max-num-batched-tokens", "16384",
            "--max-num-seqs", "64", "--kv-transfer-config", json.dumps(connector)]


def check_reuse(mp, api, report):
    prompt = uuid.uuid4().hex + " The cache holds a sequence of tokens." * 190
    probe = dict(model=oc["ALIAS"], prompt=prompt, max_tokens=8, temperature=0, ignore_eos=True)
    evidence = {}
    for phase in ("cold", "warm"):
        before = shared["external_hits"]()
        response = json.loads(shared["request"]("/v1/completions", probe, 300))
        usage = response["usage"]
        if usage["prompt_tokens"] < 512 or not usage["completion_tokens"] > 0:
            raise RuntimeError(f"invalid {phase} MP probe completion: {usage}")
        after = shared["external_hits"]()
        evidence[phase] = dict(usage=usage, before=before, after=after)
        path = report / "mp-reuse.json"
        path.write_text(json.dumps(evidence, indent=2))
        if phase == "warm":
            if before is None:
                raise RuntimeError("missing external hit counter before warm request")
            def increased():
                value = shared["external_hits"]()
                return value if value is not None and value > before else None
            evidence[phase]["after"] = shared["wait_until"]([mp, api], increased, 90, "no new MP KV hits")
            path.write_text(json.dumps(evidence, indent=2))


def run():
    import torch
    if not torch.version.hip or torch.cuda.device_count() != 8:
        raise RuntimeError("expected an eight-HCU allocation")
    model = Path(os.environ["DEEPSEEK_MODEL"])
    if model.name != oc["MODEL"] or not (model / "config.json").is_file():
        raise ValueError(f"expected the mounted {oc['MODEL']} weights: {model}")
    report = Path(os.environ["CI_REPORT_DIR"])
    payload = report.parent / "oc-inputs"
    source = Path(os.environ["OC_DATA"])
    oc["prepare"](source, payload)
    cfg = report / "weekly_eval.py"
    cfg.write_text(oc["config"](payload, model), encoding="utf-8")
    env_root = Path(os.environ["OC_ENV"])
    ocbin = env_root / "venv/bin/opencompass"
    # Subprocesses launched by the LocalRunner must use the evaluator's Python.
    env = {**os.environ, "PATH": str(ocbin.parent) + os.pathsep + os.environ["PATH"],
           "VIRTUAL_ENV": str(ocbin.parent.parent)}
    for key in ("PYTHONPATH", "PYTHONHOME", "DATASET_SOURCE"):
        env.pop(key, None)
    def evaluate(*args):
        subprocess.run([str(ocbin), *args], env=env, check=True)
    subprocess.run([str(ocbin.parent / "python"), "-c",
                    "from mmengine.config import Config; import sys; c=Config.fromfile(sys.argv[1]); "
                    "assert len(c.datasets)==3 and len(c.models)==1", str(cfg)], env=env, check=True)
    os.environ.pop("LMCACHE_CONFIG_FILE", None)
    os.environ.update(NCCL_GRAPH_MIXING_SUPPORT="1", PYTHONHASHSEED="0",
                      LMCACHE_LOG_LEVEL="INFO", VLLM_LOGGING_LEVEL="INFO")
    with shared["service"](mp_server(), report / "lmcache-mp.log") as mp:
        http, wait = shared["request"], shared["wait_until"]
        wait([mp], shared["mp_listening"], 120, "LMCache MP not ready")
        with shared["service"](serve(model), report / "vllm.log") as api:
            wait([mp, api], lambda: any(m["id"] == oc["ALIAS"] for m in
                                   json.loads(http("/v1/models"))["data"]), 2700, "DeepSeek not ready")
            check_reuse(mp, api, report)
            work = Path(os.environ["RUNNER_TEMP"]) / "oc-infer"
            evaluate(str(cfg), "-m", "infer", "-w", str(work), "--max-num-workers", "1")
            roots = list(work.glob("*/predictions"))
            if len(roots) != 1:
                raise ValueError("expected one OpenCompass inference run")
            oc["predictions"](roots[0].parent)
            target = payload / "work/weekly/predictions/deepseek-weekly"
            target.mkdir(parents=True)
            for name in oc["COUNTS"]:
                shutil.copyfile(roots[0] / "deepseek-weekly" / (name + ".json"), target / (name + ".json"))


if __name__ == "__main__":
    run()
