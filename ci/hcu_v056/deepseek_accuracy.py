"""Run only inference on the eight-HCU pod; never evaluate generated Python here."""
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import uuid

HERE = Path(__file__).parent
oc = runpy.run_path(str(HERE / "weekly_oc.py"))
shared = runpy.run_path(str(HERE / "test_qwen_mp.py"))
disk_parent = runpy.run_path(str(HERE / "doc_models.py"))["disk_parent"]


def serve(model):
    connector = dict(kv_connector="LMCacheConnectorV1Dynamic", kv_role="kv_both",
                     kv_connector_module_path="lmcache.integration.vllm.lmcache_connector_v1")
    return [sys.executable, "-I", "-c", "from vllm.entrypoints.cli.main import main; main()",
            "serve", str(model), "--served-model-name", oc["ALIAS"], "--host", "127.0.0.1",
            "--port", "20013", "--trust-remote-code", "--tensor-parallel-size", "8",
            "--attention-backend", "FLASHMLA", "--moe-backend", "aiter", "--kv-cache-dtype",
            "fp8_e4m3", "--enable-prefix-caching", "--enable-auto-tool-choice",
            "--tool-call-parser", "deepseek_v3", "--reasoning-parser", "deepseek_r1",
            "--max-model-len", "131072", "--max-num-batched-tokens", "16384",
            "--max-num-seqs", "64", "--kv-transfer-config", json.dumps(connector)]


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
    with tempfile.TemporaryDirectory(prefix="deepseek-kv-", dir=disk_parent()) as scratch:
        disk = Path(scratch)
        lmc = report / "lmcache.yaml"
        # Keep pinned CPU staging memory, but disable CPU hot-cache reads:
        # the only configured external storage that can satisfy a hit is LocalDisk.
        lmc.write_text(f'chunk_size: 256\nlocal_cpu: false\nmax_local_cpu_size: 4\n'
                       f'local_disk: "file://{disk}"\nlocal_disk_path_sharding: by_gpu\n'
                       'max_local_disk_size: 1\nextra_config:\n  use_odirect: true\n')
        os.environ.update(LMCACHE_CONFIG_FILE=str(lmc), LMCACHE_LOG_LEVEL="INFO",
                          VLLM_SERVER_DEV_MODE="1", VLLM_LOGGING_LEVEL="INFO")
        http, wait = shared["request"], shared["wait_until"]
        with shared["service"](serve(model), report / "vllm.log") as api:
            wait([api], lambda: any(m["id"] == oc["ALIAS"] for m in
                                   json.loads(http("/v1/models"))["data"]), 2700, "DeepSeek not ready")
            probe = dict(model=oc["ALIAS"], prompt=uuid.uuid4().hex + " Explain a cache." * 512,
                         max_tokens=4, temperature=0)
            def generate():
                if not json.loads(http("/v1/completions", probe, 300))["usage"]["completion_tokens"]:
                    raise RuntimeError("offload probe produced no completion")
            generate()
            wait([api], lambda: any(p.stat().st_size for p in disk.rglob("*.pt")), 120, "no KV on disk")
            # Reset only the vLLM prefix cache, not LMCache. A repeated request by
            # itself is not evidence of disk retrieval while prefix caching is on.
            http("/reset_prefix_cache", {}, 60)
            before = shared["external_hits"]() or 0
            generate()
            after = wait([api], lambda: (v if (v := shared["external_hits"]()) is not None and
                                           v > before else None), 120, "no new external KV hits")
            (report / "disk-reuse.json").write_text(json.dumps(dict(before=before, after=after)))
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
