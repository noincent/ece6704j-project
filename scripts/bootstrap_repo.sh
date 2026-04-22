#!/usr/bin/env bash
set -euo pipefail

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"

echo "Environment ready."
echo "Next steps:"
echo "  1) make build-corpus"
echo "  2) make build-index"
echo "  3) make run-offline"
