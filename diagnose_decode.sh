#!/usr/bin/env bash
# Teacher forcing, greedy decoding, shuffled images, and EOS behavior.
# Uses one finished checkpoint. This does not train.
set -euo pipefail

CHECKPOINT=checkpoints/hybrid_d/model-step50000.pt
OUT=checkpoints/hybrid_d/decode_diagnosis.json
SPLIT=validate
BATCH=32
SEED=441

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
mkdir -p "$(dirname "$OUT")"

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

python3 -m im2latex_baseline.diagnose_decode \
  --checkpoint "$CHECKPOINT" \
  --data-root "${IM2LATEX_DATA:-$HOME/data/im2latex}" \
  --split "$SPLIT" \
  --batch-size "$BATCH" \
  --num-workers 0 \
  --seed "$SEED" \
  --output "$OUT"
