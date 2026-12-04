#!/usr/bin/env bash
# Maintainer acceptance check; only consumes the candidate archives and benchmark
# inputs. No HCU, model inference, generated Python, network or cluster home.
set -euo pipefail
work=${1:?release staging directory}
prefix=/tmp/lmcache-v056-oc055-r1
ci=$(cd "$(dirname "$0")" && pwd)
check=$(mktemp -d "$work/accept.XXXXXXXX")
mkdir "$check/env"
tar -xzf "$work/weekly-oc-env.tgz" -C "$check/env"
python3.9 "$ci/weekly_oc.py" prepare /public/opendas/DL_DATA/opencompass_data "$check/inputs"
docker load -i "$work/weekly-oc-score-image.tar.gz" >/dev/null
docker run --rm --pull never --network none --cap-drop ALL --security-opt no-new-privileges \
  --pids-limit 512 --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp:exec,size=2g \
  -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e "PATH=$prefix/venv/bin:/usr/bin:/bin" -v "$check/env:$prefix:ro" \
  -v "$check/inputs:/inputs:ro" -v "$ci/weekly_oc.py:/config/weekly_oc.py:ro" \
  -w /tmp "$(cat "$work/score.iid")" sh -ec '
    opencompass --help >/dev/null
    python /config/weekly_oc.py config /inputs /unused /tmp/config_weekly.py
    python -c "from mmengine.config import Config; c=Config.fromfile(\"/tmp/config_weekly.py\"); assert len(c.datasets)==3 and len(c.models)==1"
    python -c "from opencompass.datasets import CMMLUDataset, GSM8KDataset, HumanevalDataset, HumanEvalEvaluator; from human_eval.data import read_problems; d=\"/inputs/data/\"; assert len(read_problems())==164; assert len(HumanevalDataset.load(d+\"humaneval/human-eval-v2-20210705.jsonl\"))==164; assert len(GSM8KDataset.load(d+\"gsm8k\")[\"test\"])==1319; assert len(CMMLUDataset.load(d+\"cmmlu\", \"computer_science\")[\"test\"])==204"
    echo "Offline bundle: CLI + config + all three dataset loaders OK (164/1319/204)"
  '
