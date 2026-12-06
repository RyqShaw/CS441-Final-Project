#!/usr/bin/env bash
# Evaluate one run folder from START to END, stepping by SAVE.
# render_match counts formulas that are the same after the spellings checked against
# the rendered pictures. token_exact_match stays in the CSV. Missing checkpoints are skipped.
# Hybrid D saves every 10000 steps, so 5000, 15000, and the other unsaved steps are skipped.
set -euo pipefail

START=5000
END=75000
SAVE=5000
RUN_DIR=checkpoints/hybrid_d

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

CSV="$RUN_DIR/val_match.csv"
JSON="$RUN_DIR/val_metrics_latest.json"
mkdir -p "$RUN_DIR"
echo "checkpoint,n,exact_match,token_exact_match,render_match,mean_edit,mean_norm_edit" > "$CSV"

for step in $(seq "$START" "$SAVE" "$END"); do
  ckpt="$RUN_DIR/model-step${step}.pt"
  if [[ ! -f "$ckpt" ]]; then
    echo "skip missing $ckpt"
    continue
  fi
  echo "evaluating $ckpt"
  python3 -m im2latex_baseline.evaluate \
    --checkpoint "$ckpt" \
    --data-root "${IM2LATEX_DATA:-$HOME/data/im2latex}" \
    --split validate \
    --limit 0 \
    --batch-size 64 \
    --num-workers 0 \
    --examples 0 \
    --output "$JSON"
  python3 - "$ckpt" "$JSON" >> "$CSV" << 'PY'
import json
import sys

checkpoint, path = sys.argv[1], sys.argv[2]
metrics = json.load(open(path, encoding="utf-8"))
token_exact = metrics.get("token_exact_match", "")
token_text = "" if token_exact == "" else f"{float(token_exact):.6f}"
render_match = metrics.get("render_match", "")
render_text = "" if render_match == "" else f"{float(render_match):.6f}"
print(
    f"{checkpoint},{metrics['n']},{metrics['exact_match']:.6f},"
    f"{token_text},{render_text},{metrics['mean_token_edit_distance']:.4f},"
    f"{metrics['mean_normalized_edit_distance']:.6f}"
)
PY
done

echo "wrote $CSV"
