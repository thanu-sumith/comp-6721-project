#!/usr/bin/env bash
# Runs every remaining CPU experiment in the right order, then refreshes the tables.
# Prerequisites: data/raw/train.csv and the team's data/splits/ in place (see README).
# NOT included on purpose (do them deliberately, once):
#   * DeBERTa:     GPU run, then scripts/ingest_predictions.py
#   * Local test:  scripts/run_local_test.py  (one-shot; pick the model from VALIDATION results first)
#   * Kaggle:      scripts/make_submission.py (needs data/raw/test.csv)
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/run_baselines.py            # skips shards that already exist
python scripts/run_truncation_ablation.py
python scripts/run_calibration.py
python scripts/run_error_analysis.py
python scripts/run_risk_coverage.py
python scripts/summarize_results.py
echo "Done. Now: ingest DeBERTa (if any), run_local_test.py once, make_submission.py, fill the report."
