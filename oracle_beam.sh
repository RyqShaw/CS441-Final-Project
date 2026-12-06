#!/usr/bin/env bash
# Oracle accuracy of the ten Beam 10 candidates on Hybrid D 50k.
# This does not train. It repeats only the width-10, alpha-0 search.
set -euo pipefail

CHECKPOINT=checkpoints/hybrid_d/model-step50000.pt
OUT=checkpoints/hybrid_d/oracle_beam.json
SPLIT=validate
BATCH=8

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
mkdir -p "$(dirname "$OUT")"

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

python3 -m im2latex_baseline.evaluate_oracle \
  --checkpoint "$CHECKPOINT" \
  --data-root "${IM2LATEX_DATA:-$HOME/data/im2latex}" \
  --split "$SPLIT" \
  --batch-size "$BATCH" \
  --num-workers 0 \
  --output "$OUT"
