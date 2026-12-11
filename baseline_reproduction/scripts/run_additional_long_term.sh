#!/usr/bin/env bash
set -euo pipefail
BASELINE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${PYTHON:-python}" "$BASELINE_DIR/run.py" --suite long_term --profile public \
  --models timemixer,timexer,timecma,s2ip,fsca,freqllm --gpus 2,3 "$@"
