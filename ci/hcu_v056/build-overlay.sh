#!/usr/bin/env bash
# Run from either the PR controller or the landed version checkout.
set -euo pipefail
src=$(realpath -e "${1:?source checkout}")
sha=${2:?expected source SHA}
ci=$(cd "$(dirname "$0")" && pwd -P)
cd "${RUNNER_TEMP:?}"
# pip's build backend starts its own git process. Give it a job-local HOME
# with one trusted checkout; leave the runner's real git config untouched.
export HOME
HOME=$(mktemp -d "$RUNNER_TEMP/wheel-home.XXXXXXXX")
git config --global --add safe.directory "$src"
[[ "$(git -C "$src" rev-parse HEAD)" == "$sha" ]]
if [[ $# == 4 ]]; then
    [[ "$(git -C "$src" show -s --format=%P HEAD)" == "$3 $4" ]]
elif [[ $# != 2 ]]; then
    exit 2
fi
dist="${GITHUB_WORKSPACE:?}/job-data/wheel"
report="$GITHUB_WORKSPACE/job-data/cpu/overlay.xml"
mkdir -p "$dist" "$(dirname "$report")"
python3 -m venv --system-site-packages "$RUNNER_TEMP/build-venv"
source "$RUNNER_TEMP/build-venv/bin/activate"
python -m pip wheel --no-index --no-deps --no-build-isolation "$src" -w "$dist"
python -I "$ci/wheel.py" record "$dist" "$sha"
python -m pip install --no-index --no-deps --ignore-installed "$dist"/*.whl
python -I -m pytest -q --import-mode=importlib "$ci/test_overlay.py" "$ci/test_contract.py" --junitxml="$report"
python -I "$ci/report.py" "$report" --require test_installed_wheel test_cli_modes test_patch_roundtrip test_wheel_identity test_external_counter
