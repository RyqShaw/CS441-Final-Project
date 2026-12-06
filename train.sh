#!/usr/bin/env bash
# Hybrid D: same Hybrid C model at 96x768.
# Learning rate is 3e-4 through step 100000, 2e-4 through 150000, then 1e-4 through 200000.
# The 46k checkpoint is d_model 128 and a 3-layer decoder. Do not resume it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

RUN_DIR=checkpoints/hybrid_d
mkdir -p "$RUN_DIR"

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

nohup python -m im2latex_baseline.train \
  --data-root "${IM2LATEX_DATA:-$HOME/data/im2latex}" \
  --run-dir "$RUN_DIR" \
  --encoder hybrid \
  --encoder-layers 2 \
  --d-model 128 \
  --nhead 4 \
  --layers 3 \
  --dim-feedforward 512 \
  --height 96 \
  --max-width 768 \
  --batch-size 128 \
  --grad-accum 1 \
  --num-workers 0 \
  --lr 3e-4 \
  --lr-milestones 100000:2e-4,150000:1e-4 \
  --max-steps 200000 \
  --checkpoint model.pt \
  --train-log train.csv \
  --val-log val.csv \
  --save-every 10000 \
  --log-every 500 \
  > "$RUN_DIR/console.log" 2>&1 &

echo "started pid $!"
echo "run dir: $RUN_DIR"
echo "follow it with: tail -f $RUN_DIR/console.log"
