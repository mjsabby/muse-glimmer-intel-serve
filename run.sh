#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
if [[ ${SETVARS_COMPLETED:-0} != 1 ]]; then
    set +u
    source /opt/intel/oneapi/setvars.sh
    set -u
fi

exec env ZES_ENABLE_SYSMAN=1 .venv/bin/python -m serve.server \
    --model meta-models/Muse-Glimmer-1.5-30B \
    --assistant meta-models/Muse-Glimmer-1.5-30B-assistant \
    --q8-assistant \
    --gpus 2 \
    --max-seq 65536 \
    --vision cpu \
    --port 8080 \
    --no-thinking
