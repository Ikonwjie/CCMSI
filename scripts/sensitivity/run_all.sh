#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/linux_env.sh
"$PYTHON" run_batch.py --suite configs/suites/sensitivity.json "$@"
