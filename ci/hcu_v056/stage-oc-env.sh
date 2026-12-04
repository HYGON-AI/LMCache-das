#!/usr/bin/env bash
# One-time maintainer build on x86_64 Linux. Never run from Weekly or a PR.
set -euo pipefail
umask 022
work=${1:?supply a new, private staging directory}
prefix=/tmp/lmcache-v056-oc055-r1
[[ "$(uname -m)" == x86_64 && -d "$work" && -O "$work" && "$work" == /* ]]
src="$work/human-eval"
commit=8d2b96aee463f2aed3c68d5d9ca2dcd24dc1e1aa
if [[ ${2:-} != --resume-runtime ]]; then
mkdir -m 700 "$prefix"   # refuse to reuse files belonging to any other run
git init -q "$src"
git -C "$src" fetch -q --depth 1 https://github.com/open-compass/human-eval.git "$commit"
git -C "$src" checkout --quiet --detach FETCH_HEAD
[[ "$(git -C "$src" rev-parse HEAD)" == "$commit" ]]
GIT_ALLOW_PROTOCOL=https git -C "$src" \
    -c url.https://github.com/open-compass/evalplus.git.insteadOf=git@github.com:open-compass/evalplus.git \
    submodule update --init --recursive --depth 1
sub=$(git -C "$src" rev-parse HEAD:evalplus)
[[ "$(git -C "$src/evalplus" rev-parse HEAD)" == "$sub" ]]
mkdir "$prefix/sources"
tar --exclude=.git -czf "$prefix/sources/human-eval-with-evalplus.tar.gz" -C "$src" .
printf 'human-eval=%s\nevalplus=%s\n' "$commit" "$sub" >"$prefix/sources/revisions.txt"
fi
[[ -O "$prefix" && ! -L "$prefix" && -s "$prefix/sources/revisions.txt" ]]
[[ "$(git -C "$src" rev-parse HEAD)" == "$commit" && "$(git -C "$src/evalplus" rev-parse HEAD)" == "$(git -C "$src" rev-parse HEAD:evalplus)" ]]
uv="$work/uv-tool/bin/uv"
if [[ ! -x "$uv" ]]; then
    python3.9 -m pip --isolated install --disable-pip-version-check --index-url https://pypi.org/simple --no-deps --target "$work/uv-tool" uv==0.8.22
fi
export UV_PYTHON_INSTALL_DIR="$prefix/python" UV_CACHE_DIR="$work/uv-cache" UV_DEFAULT_INDEX=https://pypi.org/simple
"$uv" python install 3.11.13
[[ -x "$prefix/venv/bin/python" ]] || "$uv" venv --managed-python --python 3.11.13 "$prefix/venv"
py="$prefix/venv/bin/python"
"$uv" pip install --build-constraint "$(dirname "$0")/weekly-build-constraints.txt" --python "$py" \
  'torch @ https://download.pytorch.org/whl/cpu/torch-2.5.1%2Bcpu-cp311-cp311-linux_x86_64.whl' \
  opencompass==0.5.5 mmengine-lite==0.11.0rc3 datasets==3.6.0 \
  pyarrow==17.0.0 fsspec==2025.3.0 pandas==2.2.3 "$src"
"$uv" pip freeze --python "$py" >"$prefix/installed.txt"
"$prefix/venv/bin/opencompass" --help >/dev/null
"$py" -c 'from opencompass.datasets import CMMLUDataset, GSM8KDataset, HumanEvalEvaluator; from opencompass.models import OpenAI; from human_eval.data import read_problems; assert len(read_problems()) == 164'
tar -C "$prefix" -czf "$work/weekly-oc-env.tgz" .
