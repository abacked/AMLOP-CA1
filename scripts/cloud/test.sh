#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-sqlite:///$PWD/.venv/cloud-mlflow.db}"
.venv/bin/python scripts/cloud/check_data.py
.venv/bin/python -m pytest tests -q -p no:cacheprovider --tb=short -W error "$@"
