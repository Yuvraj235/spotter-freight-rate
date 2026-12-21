#!/usr/bin/env bash
# Full pipeline: exploration -> time-based backtest -> final model + predictions -> Spotter scorer
set -euo pipefail
python analysis.py
python evaluate.py
python train_and_predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
