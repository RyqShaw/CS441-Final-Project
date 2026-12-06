"""Save a preview that shows whether each image matches its LaTeX label."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from im2latex_baseline.dataset import (
    default_data_root,
    load_formula_image,
    load_split,
    read_formulas,
    resolve_data_root,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview IM2LATEX image and formula pairs")
    parser.add_argument("--data-root", type=Path, default=default_data_root())
    parser.add_argument("--split", default="train")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/data_preview.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = resolve_data_root(args.data_root)
    formulas = read_formulas(root / "im2latex_formulas.lst")
    examples, stats = load_split(root, args.split, formulas, max_tokens=10**9)
    print(
        f"{args.split} kept {stats.kept}/{stats.listed} "
        f"bad_index={stats.bad_index} missing={stats.missing_image}"
    )
    chosen = examples[: args.count]
    if not chosen:
        raise SystemExit(f"No examples in {root}")
    tiles = []
    for example in chosen:
        image, _width = load_formula_image(example.image_path, height=64, max_width=900)
        picture = Image.fromarray(((1.0 - image) * 255).astype("uint8"), mode="L")
        picture = ImageOps.expand(picture.convert("RGB"), border=8, fill="white")
        label = example.formula[:180]
        print(f"{example.image_path.name}: {label}")
        caption_height = 48
        tile = Image.new("RGB", (picture.width, picture.height + caption_height), "white")
        tile.paste(picture, (0, 0))
        ImageDraw.Draw(tile).text((8, picture.height + 8), label, fill="black")
        tiles.append(tile)
    width = max(tile.width for tile in tiles)
    height = sum(tile.height for tile in tiles) + 8 * (len(tiles) - 1)
    sheet = Image.new("RGB", (width, height), (230, 230, 230))
    y = 0
    for tile in tiles:
        sheet.paste(tile, (0, y))
        y += tile.height + 8
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
