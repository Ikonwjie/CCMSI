#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo 'Usage: bash baseline_reproduction/scripts/run_model.sh <model> [run.py options]; models: calf timellm gpt4ts patchtst itransformer crossformer timesnet micn dlinear timemixer timexer timecma s2ip fsca freqllm' >&2
  exit 2
fi
BASELINE_MODEL="$1"
shift
BASELINE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${PYTHON:-python}" "$BASELINE_DIR/run.py" --models "$BASELINE_MODEL" "$@"
