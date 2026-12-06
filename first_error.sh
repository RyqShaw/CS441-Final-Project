#!/usr/bin/env bash
# First-error analysis for Hybrid D 50k and Hybrid C 46k.
# Teacher forcing plus greedy decoding. This does not train.
set -euo pipefail

D_CKPT=checkpoints/hybrid_d/model-step50000.pt
C_CKPT=checkpoints/hybrid_c/model-step46000.pt
D_OUT=checkpoints/hybrid_d/first_error.json
C_OUT=checkpoints/hybrid_c/first_error.json
SPLIT=validate
BATCH=32

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
mkdir -p "$(dirname "$D_OUT")" "$(dirname "$C_OUT")"

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

run_one() {
  local ckpt="$1"
  local out="$2"
  if [[ ! -f "$ckpt" ]]; then
    echo "skip missing checkpoint: $ckpt"
    return 0
  fi
  python3 -m im2latex_baseline.diagnose_first_error \
    --checkpoint "$ckpt" \
    --data-root "${IM2LATEX_DATA:-$HOME/data/im2latex}" \
    --split "$SPLIT" \
    --batch-size "$BATCH" \
    --num-workers 0 \
    --output "$out"
}

run_one "$D_CKPT" "$D_OUT"
run_one "$C_CKPT" "$C_OUT"

if [[ -f "$D_OUT" && -f "$C_OUT" ]]; then
  python3 -m im2latex_baseline.diagnose_first_error --compare "$D_OUT" "$C_OUT"
fi
