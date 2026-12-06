#!/usr/bin/env bash
# Move IM2LATEX pages with no visible ink out of formula_images.
#
# A blank page paired with a real formula cannot be learned. This keeps the
# PNG and writes a manifest, so the file can be moved back. It does not delete
# every formula that starts with %. A leading % stays when the page has ink.
#
# On the Jupyter host, from ~/labs/image2latex:
#   bash remove_blank_images.sh
# Preview without moving:
#   bash remove_blank_images.sh --dry-run
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

DATA_ROOT="${IM2LATEX_DATA:-$HOME/data/im2latex}"

python3 - "$DATA_ROOT" "$DRY_RUN" << 'PY'
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

data_root = Path(sys.argv[1]).expanduser()
if not (data_root / "im2latex_formulas.lst").is_file():
    nested = data_root / "data"
    if (nested / "im2latex_formulas.lst").is_file():
        data_root = nested
dry_run = sys.argv[2] == "1"
image_root = data_root / "formula_images"
quarantine = data_root / "blank_images"
if not image_root.is_dir():
    raise SystemExit(f"Missing image directory: {image_root}")

def listed_images(split_name: str) -> list[str]:
    names = []
    with (data_root / f"im2latex_{split_name}.lst").open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            names.append(line.split()[1] + ".png")
    return names

def has_visible_ink(path: Path) -> bool:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Palette images with Transparency")
        image = Image.open(path)
        image.load()
        alpha = np.asarray(image.convert("RGBA").getchannel("A"))
    return bool(alpha.max() > 0)

seen: set[str] = set()
jobs: list[tuple[str, str]] = []
for split_name in ("train", "validate"):
    for name in listed_images(split_name):
        if name in seen:
            continue
        seen.add(name)
        jobs.append((split_name, name))

if not dry_run:
    quarantine.mkdir(parents=True, exist_ok=True)
manifest_lines = []
blank_counts = {"train": 0, "validate": 0}
checked = 0
for split_name, name in jobs:
    checked += 1
    source = image_root / name
    if not source.is_file():
        continue
    if has_visible_ink(source):
        if checked % 2000 == 0:
            print(f"checked {checked}/{len(jobs)}", flush=True)
        continue
    blank_counts[split_name] += 1
    destination = quarantine / name
    manifest_lines.append(f"{split_name}\t{name}")
    print(f"blank {split_name} {name}", flush=True)
    if not dry_run:
        if destination.exists():
            raise SystemExit(f"Refusing to overwrite {destination}")
        shutil.move(source, destination)
    if checked % 2000 == 0:
        print(f"checked {checked}/{len(jobs)}", flush=True)

if not dry_run:
    (quarantine / "manifest.tsv").write_text(
        "split\timage\n" + "\n".join(manifest_lines) + ("\n" if manifest_lines else ""),
        encoding="utf-8",
    )

print(
    f"checked {checked} train/validate images | "
    f"blank train {blank_counts['train']} | blank validate {blank_counts['validate']}"
)
if dry_run:
    print("dry run: no files moved")
else:
    print(f"moved blank images to {quarantine}")
    print("The next training run builds a new image cache because those formulas are now missing.")
PY
