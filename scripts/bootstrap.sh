#!/usr/bin/env bash
set -euo pipefail

mkdir -p data/raw data/interim data/processed data/external models reports/figures
python -m risklens.data.validate
python -m risklens.data.split
python -m risklens.features.pipeline
python -m risklens.training.train
python -m risklens.training.evaluate
python -m risklens.training.ablation
echo "RiskLens end-to-end pipeline bootstrap complete."