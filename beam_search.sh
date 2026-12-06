#!/usr/bin/env bash
# Beam search on Hybrid D 50k. This does not train.
# Beam 1 has to match greedy decoding before the wider beams are meaningful.
set -euo pipefail

CHECKPOINT=checkpoints/hybrid_d/model-step50000.pt
OUT=checkpoints/hybrid_d/beam_search.json
SPLIT=validate
BATCH=8

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
mkdir -p "$(dirname "$OUT")"

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

python3 -m im2latex_baseline.evaluate_beam \
  --checkpoint "$CHECKPOINT" \
  --data-root "${IM2LATEX_DATA:-$HOME/data/im2latex}" \
  --split "$SPLIT" \
  --batch-size "$BATCH" \
  --num-workers 0 \
  --output "$OUT"
