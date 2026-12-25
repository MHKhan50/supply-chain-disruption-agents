#!/bin/bash
# Installs the package, runs the tests, downloads SupplyGraph (not committed) and runs the full backtest (~30 s on CPU).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m pip install -q -e ".[dev]"
python3 -m pytest -q
supplywatch --data data --out results --figures figures
