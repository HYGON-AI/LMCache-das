"""Offline OpenCompass inputs, config and fail-closed scoring for the TP8 Weekly."""
import ast
import hashlib
import json
import math
from pathlib import Path
import sys
import tarfile

MODEL = "DeepSeek-R1-0528-Channel-INT8-w8a8"
ALIAS = "hygon/" + MODEL
COUNTS = {"openai_humaneval": 164, "gsm8k": 1319, "cmmlu-computer_science": 204}
METRICS = {"openai_humaneval": "humaneval_pass@1", "gsm8k": "accuracy",
           "cmmlu-computer_science": "accuracy"}
FILES = {
    "humaneval/human-eval-v2-20210705.jsonl": "1d49078ba3e2b196b9344535bef34a43021f038fad9561d6ee7c53450609a6a2",
    "gsm8k/train.jsonl": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "gsm8k/test.jsonl": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    "cmmlu/dev/computer_science.csv": "73d4e0b6280067ded704dbe3ff41c0e8e7d2c966479a000d828d9f5a15feedd0",
    "cmmlu/test/computer_science.csv": "5a0ba2cf68147a330ac37a34cf4c68bd4590d9f5dd7e5ea5eee7b49fbe9ded6b",
}
ARCHIVE = Path("/ci_public/lmcache-das/assets/test-tool/lmcache_test_tool-b01d189144ebbf37f3f1bfafe7ea4452dba6053f.tar")


def prepare(data, dest):
    for name, expected in FILES.items():
        raw = (data / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"unexpected dataset: {name}")
        target = dest / "data" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != "66401598f4f5936cf88c27dca500356788156fbe8ca972009e868ae69b7faa9e":
        raise ValueError("unexpected legacy test-tool archive")
    with tarfile.open(ARCHIVE) as tf:
        src = tf.extractfile("cases/3-vllm-func/103-vllm-demo-cmmlu_prompt_long.py").read()
    values = {n.targets[0].id: n.value for n in ast.parse(src).body
              if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    prefix = ast.literal_eval(values["DEFAULT_LONG_PREFIX_TEXT"].func.value).strip()
    repeat = ast.literal_eval(values["DEFAULT_LONG_PREFIX_REPEAT"])
    (dest / "prefix.txt").write_text("\n\n".join(
        f"[SharedConversationBlock {i + 1}]\n{prefix}" for i in range(repeat)), encoding="utf-8")


def config(dest, model_path):
    data = dest / "data"
    prefix = (dest / "prefix.txt").read_text(encoding="utf-8")
    return f'''from mmengine.config import read_base
with read_base():
    from opencompass.configs.datasets.humaneval.humaneval_gen import humaneval_datasets
    from opencompass.configs.datasets.gsm8k.gsm8k_gen import gsm8k_datasets
    from opencompass.configs.datasets.cmmlu.cmmlu_gen import cmmlu_datasets
from opencompass.models import OpenAI
humaneval_datasets[0]["path"] = {str(data / next(iter(FILES)))!r}
gsm8k_datasets[0]["path"] = {str(data / "gsm8k")!r}
cmmlu = [ds for ds in cmmlu_datasets if ds["name"] == "computer_science"][0]
cmmlu["path"] = {str(data / "cmmlu")!r}
cmmlu["infer_cfg"]["prompt_template"]["template"]["round"][0]["prompt"] = {prefix!r} + "\\n\\n" + cmmlu["infer_cfg"]["prompt_template"]["template"]["round"][0]["prompt"]
cmmlu["infer_cfg"]["inferencer"]["max_out_len"] = 256
for ds in humaneval_datasets + gsm8k_datasets:
    ds["infer_cfg"]["inferencer"]["max_out_len"] = 2048
datasets = humaneval_datasets + gsm8k_datasets + [cmmlu]
models = [dict(type=OpenAI, abbr="deepseek-weekly", path={ALIAS!r},
               tokenizer_path={str(model_path)!r}, max_seq_len=131072,
               openai_api_base="http://127.0.0.1:20013/v1/chat/completions",
               key="EMPTY", temperature=0, batch_size=32, max_out_len=2048,
               extra_body=dict(top_p=1.0, seed=42))]
'''


def predictions(root):
    for name, count in COUNTS.items():
        p = root / "predictions" / "deepseek-weekly" / (name + ".json")
        records = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(records, dict) or set(records) != {str(i) for i in range(count)}:
            raise ValueError(f"incomplete predictions for {name}: expected {count}")
        if any(not isinstance(r.get("prediction"), str) or not r["prediction"].strip() for r in records.values()):
            raise ValueError(f"empty or invalid model output: {name}")


def scores(root, report):
    predictions(root)
    table = {}
    for name, metric in METRICS.items():
        r = json.loads((root / "results" / "deepseek-weekly" / (name + ".json")).read_text())
        value = r.get(metric)
        if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 100:
            raise ValueError(f"missing/invalid {name}/{metric}")
        table[name] = dict(metric=metric, count=COUNTS[name], score=value,
                           threshold=None if name.startswith("cmmlu") else 70)
    report.write_text(json.dumps(table, indent=2))
    print(report.read_text())
    if any(v["threshold"] is not None and v["score"] < v["threshold"] for v in table.values()):
        raise ValueError("HumanEval and GSM8K must each score at least 70")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "config":
        dest, model, output = map(Path, args)
        output.write_text(config(dest, model), encoding="utf-8")
    elif cmd == "score":
        scores(*map(Path, args))
    elif cmd == "prepare":
        prepare(*map(Path, args))
    else:
        raise SystemExit(2)
