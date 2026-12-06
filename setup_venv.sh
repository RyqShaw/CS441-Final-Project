#!/usr/bin/env bash
# Create .venv and install the image-to-LaTeX training dependencies.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"

if ! "$PYTHON" -m venv --help >/dev/null 2>&1; then
  echo "The venv module is missing for ${PYTHON}." >&2
  echo "Install python3-venv, then run this script again." >&2
  exit 1
fi

if [[ ! -d .venv ]]; then
  "$PYTHON" -m venv .venv
  echo "Created .venv"
else
  echo "Using existing .venv"
fi

# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python - << 'PY'
import torch

print(f"torch {torch.__version__}")
print(f"cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    print(f"gpu: {torch.cuda.get_device_name(0)}")
    print(f"memory: {free / 1024 ** 2:.0f} MiB free of {total / 1024 ** 2:.0f} MiB")
PY

echo
echo "Activate the environment with:"
echo "  source .venv/bin/activate"
echo
echo "On the Jupyter host the dataset is ~/data/im2latex/data."
echo "Measure the largest training batch with:"
echo "  python -m im2latex_baseline.probe_batch --data-root ~/data/im2latex"
