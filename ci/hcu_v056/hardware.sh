#!/usr/bin/env bash
set -euo pipefail
cd "${RUNNER_TEMP:?}"
root="${GITHUB_WORKSPACE:?}"
ci="$root/controller/ci/hcu_v056"
case "${1:-candidate}" in
    controller|candidate) src="$root/${1:-candidate}" ;;
    *) exit 2 ;;
esac
out="$root/job-data/reports"
mkdir -p "$out"
export CI_REPORT_DIR="$out"
revision() { git -c safe.directory="$1" -C "$1" rev-parse HEAD; }
[[ "$(revision "$root/controller")" == "$CONTROLLER_SHA" ]]
[[ "$(revision "$src")" == "$TEST_SHA" ]]
case "${HCU_SUITE:?}:${TEST_TP:?}" in
    unit:1|qwen-cpu:2|qwen-disk:2|qwen-mp:8|glm-cpu:8|glm-fs:8|q35-small:1|q35-moe:2|deepseek-accuracy:8) ;;
    *) echo "::error::Invalid HCU suite/TP combination"; exit 1 ;;
esac
printf 'controller=%s\npr_head=%s\nmerge=%s\n' "$CONTROLLER_SHA" "$HEAD_SHA" "$TEST_SHA" > "$out/revisions.txt"

# The PR workflow performs its pod preflight before invoking this shared step.
# Job shells are non-login shells. The pinned DTK image's env script selects
# the installed driver (or its bundled SMI libraries) before importing torch.
set +u
source /opt/dtk/env.sh
set -u
python3 -m venv --system-site-packages "$RUNNER_TEMP/lmcache-venv"
source "$RUNNER_TEMP/lmcache-venv/bin/activate"
export PIP_NO_INDEX=1
arch="$(python -I "$ci/runtime.py" arch)"
[[ "$arch" =~ ^gfx[0-9a-f]+$ ]] || { echo "::error::Expected one HIP architecture from preflight"; exit 1; }
python -I "$ci/runtime.py" image-copy | tee -a "$out/revisions.txt"
python -I "$ci/wheel.py" verify "$root/job-data/overlay-wheel" "$TEST_SHA" | tee "$out/wheel.json"
python -m pip install --no-index --no-deps --ignore-installed "$root"/job-data/overlay-wheel/*.whl
unset SKIP_LMCACHE_HCU_PATCH
python -I "$ci/runtime.py" installed
cli="$VIRTUAL_ENV/bin/lmcache-hcu-apply-patches"
cleanup() {
    original=$?
    trap - EXIT
    set +e
    "$cli" --mode uninstall
    cleanup_rc=$?
    if ((original != 0)); then exit "$original"; fi
    exit "$cleanup_rc"
}
trap cleanup EXIT
"$cli" --mode install
if [[ "$HCU_SUITE" == unit ]]; then
    python -I -m pytest -q --import-mode=importlib "$ci/test_device.py" --junitxml="$out/hcu.xml"
    python -I "$ci/report.py" "$out/hcu.xml" --require test_hip_allocation test_mp_connector
    # Only use the exact source archive for its test fixtures. Never rebuild lmcache.
    LMCACHEPATH="$(python -I "$ci/upstream.py" /ci_public/lmcache-das/assets/upstream/lmcache-0.5.6-3e11e108.tar.gz "$RUNNER_TEMP/upstream-fixtures")"
    export LMCACHEPATH
    python -I "$ci/regression.py" "$src" "$root/controller" "$RUNNER_TEMP" "$out"
elif [[ "$HCU_SUITE" == deepseek-accuracy ]]; then
    python -I "$ci/deepseek_accuracy.py"
else
    case "$HCU_SUITE" in
        qwen-*) export MODEL_PATH="${QWEN_MODEL:-/public/opendas/DL_DATA/llm-models/qwen3/Qwen3-8B}" ;;
        glm-*) export MODEL_PATH="${GLM_MODEL:-/mnt/data/llm-models/GLM-5.1-Channel-INT4-w4a8}" ;;
        q35-small) export MODEL_PATH="${Q35_SMALL_MODEL:-/mnt/data/llm-models/Qwen3.5-0.8B/Qwen3.5-0.8B}" ;;
        q35-moe) export MODEL_PATH="${Q35_MOE_MODEL:-/public/opendas/DL_DATA/llm-models/qwen3.5/Qwen3.5-35B-A3B}" ;;
    esac
    python -I -m pytest -q --import-mode=importlib "$ci/doc_models.py" --junitxml="$out/model.xml"
    python -I "$ci/report.py" "$out/model.xml" --require test_documented_model
fi
