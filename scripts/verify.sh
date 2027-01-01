#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-python3}"
work_dir="$(mktemp -d)"
trap 'rm -rf "$work_dir"' EXIT
"$python_bin" -B DeltaDB-Artifact/scripts/exp8_v5_lifecycle.py --out-json "$work_dir/lifecycle.json"
"$python_bin" -B experiments/2027-01-01_r17_multiwriter_and_crossmodel/test_multiwriter_mvcc.py
