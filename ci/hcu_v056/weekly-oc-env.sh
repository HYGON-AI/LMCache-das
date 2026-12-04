#!/usr/bin/env bash
# Build a separate portable CPU Python on Ubuntu 22.04. No pip changes in vLLM.
set -euo pipefail
dest="${OC_ENV:?}"
mkdir -m 755 "$dest"
python3 -m venv "$RUNNER_TEMP/oc-bootstrap"
"$RUNNER_TEMP/oc-bootstrap/bin/pip" install uv==0.8.22
uv="$RUNNER_TEMP/oc-bootstrap/bin/uv"
export UV_PYTHON_INSTALL_DIR="$dest/python"
"$uv" python install 3.11.13
"$uv" venv --managed-python --python 3.11.13 "$dest/venv"
py="$dest/venv/bin/python"
# human-eval's pinned setup.py imports pkg_resources during its isolated build.
"$uv" pip install --build-constraint "$(dirname "$0")/weekly-build-constraints.txt" --python "$py" \
  'torch @ https://download.pytorch.org/whl/cpu/torch-2.5.1%2Bcpu-cp311-cp311-linux_x86_64.whl' opencompass==0.5.5 \
  'human-eval @ git+https://github.com/open-compass/human-eval.git@8d2b96aee463f2aed3c68d5d9ca2dcd24dc1e1aa'
"$dest/venv/bin/opencompass" --help >/dev/null
"$py" -c 'from opencompass.datasets import CMMLUDataset, GSM8KDataset, HumanEvalEvaluator; from opencompass.models import OpenAI; from human_eval.data import HUMAN_EVAL; import os; assert os.path.isfile(HUMAN_EVAL)'
"$uv" pip freeze --python "$py" > "$dest/installed.txt"
tar -C "$dest" -czf "$RUNNER_TEMP/weekly-oc-env.tgz" .
