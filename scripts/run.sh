#!/bin/bash
# Downloads SupplyGraph from the authors' GitHub repository (not committed), runs tests and the backtest (< 1 minute).
set -e
cd "$(dirname "$0")/.."
python3 -m pip install --user -q numpy pandas scikit-learn pytest
PYTHONPATH=src python3 -m pytest -q
PYTHONPATH=src python3 -m supplywatch.run
