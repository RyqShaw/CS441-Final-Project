#!/usr/bin/env bash
# Greedy predictions for Hybrid D 50k, then a rendered comparison of notation and structure.
# Requires pdflatex for the pictures. PDF pages are converted with PyMuPDF when it is
# installed, otherwise pdftoppm, pdftocairo, or Ghostscript. Notation counts are written either way.
set -euo pipefail

CHECKPOINT=checkpoints/hybrid_d/model-step50000.pt
OUT=checkpoints/hybrid_d/render_compare.json
SPLIT=validate
BATCH=32

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
mkdir -p "$(dirname "$OUT")"

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

python3 -m im2latex_baseline.render_compare \
  --checkpoint "$CHECKPOINT" \
  --data-root "${IM2LATEX_DATA:-$HOME/data/im2latex}" \
  --split "$SPLIT" \
  --batch-size "$BATCH" \
  --num-workers 0 \
  --output "$OUT"
