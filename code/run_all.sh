#!/usr/bin/env bash
# Rebuild every result in results/ (everything the report reads) from the saved
# minute-level data in code/failure_prediction/build/.
#
#   bash code/run_all.sh                          # uses $PYTHON or `python`
#   PYTHON=/path/to/python bash code/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export FAILURE_PREDICTION_DIR=$(cd "${FAILURE_PREDICTION_DIR:-code/failure_prediction}" && pwd)

for sys in bank telecom; do
  for split in chrono cv; do
    for inputs in level change; do
      echo "=== $sys: LSTM $split-$inputs ==="
      "$PY" -u code/run_lstm.py --system "$sys" --split "$split" --inputs "$inputs"
    done
    echo "=== $sys: logistic regression $split-level ==="
    "$PY" -u code/run_lstm.py --system "$sys" --split "$split" --model logreg
  done
  echo "=== $sys: drift, exploration, LSTM study ==="
  "$PY" code/export_drift.py "$sys" > /dev/null
  "$PY" code/export_eda.py "$sys"
  "$PY" -u code/study_lstm.py "$sys"
done
echo "all done"
