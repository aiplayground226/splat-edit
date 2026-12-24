#!/bin/bash
# Rebuild the splat-edit release demo: run every recipe in demo/recipes/, then compose the sheets.
# Run from the project folder: bash demo/make_demo.sh
set -u
cd "$(dirname "$0")/.."
SE="env PYTHONPATH=. CUDA_VISIBLE_DEVICES= .venv/bin/python -m splat_edit"
mkdir -p demo/work demo/reports
for r in demo/recipes/*.json; do
  n=$(basename "$r" .json)
  $SE apply "$r" --report "demo/reports/$n.report.json" > "demo/reports/$n.log" 2>&1 || echo "FAILED: $n"
done
.venv/bin/python demo/compose_demo.py
