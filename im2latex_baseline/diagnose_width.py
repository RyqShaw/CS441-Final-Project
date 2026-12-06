"""Count formulas that the canvas squeezes, and score them if predictions exist.

A formula is clipped when its ink is wider than max_width/height times its
height. Hybrid C (64x512) and Hybrid D (96x768) share that limit of 8.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from im2latex_baseline.dataset import load_split, read_formulas, resolve_data_root
from im2latex_baseline.vocab import content_tokens, tokenize_latex


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure horizontal clipping of formula images")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--split", choices=("train", "validate", "test"), default="validate")
    parser.add_argument("--height", type=int, default=96)
    parser.add_argument("--max-width", type=int, default=768)
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Read height, max width, and max tokens from this file.")
    parser.add_argument("--predictions", type=Path, default=None, help="evaluate.py JSON with one row per formula.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Measure the first N kept formulas. 0 measures all.")
    parser.add_argument("--output", type=Path, default=Path("width_clip.txt"))
    return parser.parse_args()


def ink_aspect(path: str) -> tuple[bool, float]:
    """Return whether the page has no ink, and the cropped width/height."""
    with Image.open(path) as image:
        image.load()
        rgba = image.convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A"))
    if int(alpha.max()) == 0:
        return True, 0.0
    background = Image.new("RGB", rgba.size, (255, 255, 255))
    background.paste(rgba, mask=rgba.getchannel("A"))
    gray = np.asarray(background.convert("L"))
    ink = gray < 255
    rows = np.flatnonzero(ink.any(axis=1))
    cols = np.flatnonzero(ink.any(axis=0))
    if len(rows) == 0 or len(cols) == 0:
        return True, 0.0
    width = int(cols[-1] - cols[0] + 1)
    height = int(rows[-1] - rows[0] + 1)
    return False, width / max(height, 1)


def length_bucket(count: int) -> str:
    if count <= 10:
        return "01-10"
    upper = min(80, ((count - 1) // 10 + 1) * 10)
    lower = upper - 9
    return f"{lower:02d}-{upper:02d}"


def checkpoint_canvas(path: Path) -> tuple[int, int, int]:
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=False)
    config = saved["config"]
    return int(config["height"]), int(config["max_width"]), int(config["max_tokens"])


def write_report(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.checkpoint is not None:
        args.height, args.max_width, args.max_tokens = checkpoint_canvas(args.checkpoint)
    if args.height < 1 or args.max_width < 1:
        raise SystemExit("--height and --max-width must be positive")
    data_root = resolve_data_root(args.data_root or Path.home() / "data" / "im2latex")
    formulas = read_formulas(data_root / "im2latex_formulas.lst")
    examples, stats = load_split(data_root, args.split, formulas, args.max_tokens)
    if args.limit > 0:
        examples = examples[: args.limit]
    ratio_limit = args.max_width / args.height
    workers = max(1, args.workers)
    paths = [str(example.image_path) for example in examples]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        measured = list(pool.map(ink_aspect, paths, chunksize=16))

    blank = sum(1 for is_blank, _ratio in measured if is_blank)
    kept = [
        (example, ratio, len(content_tokens(example.tokens)))
        for example, (is_blank, ratio) in zip(examples, measured)
        if not is_blank
    ]
    clipped = [item for item in kept if item[1] > ratio_limit]
    clipped_ratios = sorted(item[1] for item in clipped)
    lines = [
        f"split {args.split}",
        f"canvas {args.height}x{args.max_width}",
        f"clip when ink width/height > {ratio_limit:.4f}",
        f"listed {stats.listed} kept {stats.kept} too_long {stats.too_long} missing {stats.missing_image}",
        f"measured {len(examples)} blank {blank} with_ink {len(kept)}",
        f"clipped {len(clipped)}/{len(kept)} = {len(clipped) / max(len(kept), 1):.4f}",
    ]
    if clipped_ratios:
        lines.append(
            f"clipped aspect median {clipped_ratios[len(clipped_ratios) // 2]:.2f} "
            f"max {clipped_ratios[-1]:.2f}"
        )
        bands = Counter()
        for _example, ratio, _length in kept:
            if ratio <= ratio_limit:
                bands["fits"] += 1
            elif ratio <= 12:
                bands["8-12"] += 1
            elif ratio <= 16:
                bands["12-16"] += 1
            else:
                bands["over 16"] += 1
        lines.append(
            "aspect bands "
            + " ".join(f"{name} {bands[name]}" for name in ("fits", "8-12", "12-16", "over 16"))
        )
    if args.predictions is not None:
        lines.extend(prediction_lines(args.predictions, kept, ratio_limit))
    report = "\n".join(lines)
    print(report)
    write_report(args.output, lines)
    print(f"wrote {args.output}")


def prediction_lines(
    path: Path,
    kept: list[tuple[object, float, int]],
    ratio_limit: float,
) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = list(payload.get("examples") or [])
    summary_n = int(payload.get("n", len(rows)))
    lines = [
        f"predictions {path}",
        f"checkpoint {payload.get('checkpoint', '')}",
        f"json rows {len(rows)} summary_n {summary_n}",
    ]
    if len(rows) != summary_n:
        lines.append("json does not contain every formula, so clip-versus-accuracy is skipped")
        return lines
    scored = []
    for row in rows:
        count = len(content_tokens(tokenize_latex(str(row["reference"]))))
        scored.append((count, bool(row["token_exact"]), int(row["edit_distance"]), str(row["reference"])))
    groups: dict[str, list[tuple[int, bool, int]]] = defaultdict(list)
    for count, exact, edit, _reference in scored:
        groups[length_bucket(count)].append((count, exact, edit))
    lines.append("length token_exact mean_edit edit_per_token")
    for name in sorted(groups):
        items = groups[name]
        exact = sum(1 for _count, ok, _edit in items if ok)
        mean_edit = sum(edit for _count, _ok, edit in items) / len(items)
        mean_norm = sum(edit / max(count, 1) for count, _ok, edit in items) / len(items)
        lines.append(
            f"{name} n={len(items)} token_exact={exact / len(items):.4f} "
            f"mean_edit={mean_edit:.2f} edit_per_token={mean_norm:.3f}"
        )

    formula_counts = Counter(item[0].formula for item in kept)
    row_counts = Counter(reference for _count, _exact, _edit, reference in scored)
    by_formula = {
        item[0].formula: item
        for item in kept
        if formula_counts[item[0].formula] == 1 and row_counts[item[0].formula] == 1
    }
    joined = []
    for count, exact, edit, reference in scored:
        item = by_formula.get(reference)
        if item is None:
            continue
        _example, ratio, _token_count = item
        joined.append((ratio > ratio_limit, count, exact, edit))
    lines.append(f"joined {len(joined)} of {len(rows)}")
    clipped_rows = [item for item in joined if item[0]]
    fitted_rows = [item for item in joined if not item[0]]
    lines.append("clipped " + rate_text(clipped_rows))
    lines.append("fits " + rate_text(fitted_rows))
    lines.append("length fits_n fits_exact clipped_n clipped_exact")
    by_length: dict[str, list[list[tuple[bool, int, int]]]] = defaultdict(lambda: [[], []])
    for is_clipped, token_count, exact, edit in joined:
        by_length[length_bucket(token_count)][1 if is_clipped else 0].append((exact, edit, token_count))
    for name in sorted(by_length):
        fitted, squeezed = by_length[name]
        lines.append(
            f"{name} {len(fitted)} {exact_rate(fitted):.4f} {len(squeezed)} {exact_rate(squeezed):.4f}"
        )
    return lines


def exact_rate(items: list[tuple[bool, int, int]]) -> float:
    if not items:
        return 0.0
    return sum(1 for exact, _edit, _count in items if exact) / len(items)


def rate_text(items: list[tuple[bool, int, bool, int]]) -> str:
    if not items:
        return "n=0"
    exact = sum(1 for _clipped, _count, ok, _edit in items if ok)
    norm = sum(edit / max(count, 1) for _clipped, count, _ok, edit in items) / len(items)
    return f"n={len(items)} token_exact={exact / len(items):.4f} edit_per_token={norm:.3f}"


if __name__ == "__main__":
    main()
