#!/usr/bin/env python3
"""Convert CROHME InkML into an IM2LATEX-100K style data root.

For each .inkml file this script:
  1. reads the pen strokes and the LaTeX "truth" label,
  2. renders the strokes to a grayscale PNG (dark ink on light paper),
     optionally with photo-like augmentation,
  3. normalizes the label to IM2LATEX style (tokens joined by single spaces),
  4. filters by length, aspect ratio and (optionally) the checkpoint vocab,
  5. writes im2latex_formulas.lst, im2latex_train.lst, im2latex_validate.lst
     and the images, so train.py can use the folder as --data-root.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

_RESAMPLE = getattr(Image, "Resampling", Image).BILINEAR
_TRANSFORM = getattr(Image, "Transform", Image)

# LaTeX command, escaped character, whitespace run, or any other single char.
TOKEN_RE = re.compile(r"\\[A-Za-z]+|\\.|\s+|.", re.S)
SYNONYMS = {"\\lt": "<", "\\gt": ">", "\\lbrace": "\\{", "\\rbrace": "\\}"}


# ----------------------------------------------------------------- labels --
def tokenize(label: str) -> list[str]:
    """IM2LATEX style: drop whitespace tokens, keep everything else."""
    tokens = [t for t in TOKEN_RE.findall(label) if not t.isspace()]
    return [SYNONYMS.get(t, t) for t in tokens]


# ----------------------------------------------------------------- InkML ---
def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def read_inkml(path: Path):
    """Return (strokes, label). Strokes are lists of (x, y). Label may be ''."""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return [], ""
    label = ""
    # Only the top-level truth annotation. Nested ones label single symbols.
    for child in root:
        if _local(child.tag) == "annotation" and child.get("type") == "truth" and child.text:
            label = child.text.strip().strip("$").strip()
            break
    strokes = []
    for el in root.iter():
        if _local(el.tag) != "trace" or not el.text:
            continue
        pts = []
        for chunk in el.text.strip().split(","):
            nums = chunk.split()
            if len(nums) < 2:
                continue
            try:
                pts.append((float(nums[0]), float(nums[1])))
            except ValueError:
                continue
        if pts:
            strokes.append(pts)
    return strokes, label


def stroke_hash(strokes) -> str:
    flat = ";".join(",".join(f"{x:.3f} {y:.3f}" for x, y in s) for s in strokes)
    return hashlib.md5(flat.encode()).hexdigest()


# --------------------------------------------------------------- rendering --
def draw_strokes(strokes, height: int, rng: random.Random, jitter: bool) -> Image.Image:
    """White strokes on black, at roughly `height` pixels tall plus padding."""
    xs = [x for s in strokes for x, _ in s]
    ys = [y for s in strokes for _, y in s]
    minx, miny = min(xs), min(ys)
    span_x, span_y = max(xs) - minx, max(ys) - miny
    span = max(span_y, span_x * 0.05, 1e-6)
    pad = height // 6
    scale = (height - 2 * pad) / span
    width = int(span_x * scale) + 2 * pad
    canvas_h = max(int(span_y * scale) + 2 * pad, 2 * pad + 2)
    img = Image.new("L", (max(width, 2 * pad + 2), canvas_h), 0)
    draw = ImageDraw.Draw(img)
    # About 2-3 px wide once the crop is rescaled to height 64.
    stroke_w = max(2, round(height / 28 * (rng.uniform(0.7, 1.5) if jitter else 1.0)))
    r = stroke_w / 2
    for s in strokes:
        pts = [((x - minx) * scale + pad, (y - miny) * scale + pad) for x, y in s]
        if len(pts) > 1:
            draw.line(pts, fill=255, width=stroke_w, joint="curve")
        for x, y in (pts if len(pts) < 3 else (pts[0], pts[-1])):
            draw.ellipse((x - r, y - r, x + r, y + r), fill=255)
    return img


def geometric(img: Image.Image, rng: random.Random, strength: float) -> Image.Image:
    w, h = img.size
    # Slant (italic-like shear).
    shear = rng.uniform(-0.25, 0.25) * strength
    dw = int(abs(shear) * h)
    img = img.transform(
        (w + dw, h), _TRANSFORM.AFFINE, (1, shear, -dw / 2 - shear * h / 2, 0, 1, 0), _RESAMPLE
    )
    # Small rotation.
    angle = max(-8.0, min(8.0, rng.gauss(0, 2.5 * strength)))
    img = img.rotate(angle, resample=_RESAMPLE, expand=True)
    # Mild corner jitter, a cheap stand-in for camera perspective.
    w, h = img.size
    j = 0.04 * strength * h

    def c(x, y):
        return (x + rng.uniform(-j, j), y + rng.uniform(-j, j))

    quad = (*c(0, 0), *c(0, h), *c(w, h), *c(w, 0))
    return img.transform((w, h), _TRANSFORM.QUAD, quad, _RESAMPLE)


def photometric(ink: Image.Image, rng: random.Random, augment: bool, strength: float) -> Image.Image:
    a = np.asarray(ink, dtype=np.float32) / 255.0
    if not augment:
        return Image.fromarray(np.clip(255 - a * 255, 0, 255).astype(np.uint8), "L")
    nrng = np.random.default_rng(rng.randrange(2**32))
    paper = 255 - rng.uniform(0, 50) * strength
    ink_level = rng.uniform(15, 100)
    out = paper - a * (paper - ink_level)
    ramp = 1 + rng.uniform(-0.08, 0.08) * strength * np.linspace(-1, 1, out.shape[1])[None, :]
    out = out * ramp + nrng.normal(0, rng.uniform(0, 6) * strength, out.shape)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "L")


def render(strokes, height: int, rng: random.Random, augment: bool, strength: float) -> Image.Image:
    img = draw_strokes(strokes, height, rng, jitter=augment)
    if augment:
        img = geometric(img, rng, strength)
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2) * strength))
    box = img.point(lambda v: 255 if v > 24 else 0).getbbox()
    if box is None:
        return photometric(img, rng, augment, strength)
    m = max(2, height // 32)
    box = (max(box[0] - m, 0), max(box[1] - m, 0), min(box[2] + m, img.width), min(box[3] + m, img.height))
    return photometric(img.crop(box), rng, augment, strength)


# ---------------------------------------------------------------- pipeline --
def find_inkml(dirs) -> list[Path]:
    files = []
    for d in dirs:
        files += [p for p in Path(d).expanduser().rglob("*") if p.suffix.lower() == ".inkml"]
    return sorted(files)


def load_vocab(checkpoint: Path):
    import torch  # only needed here

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    vocab = {str(t) for t in ckpt["vocab"]}
    return vocab, int(ckpt.get("config", {}).get("max_tokens", 80))


def build_split(split, files, args, vocab, rng, formulas, formula_index, exclude, img_dir):
    rows, drops, oov = [], Counter(), Counter()
    seen = set()
    for n, path in enumerate(files):
        strokes, label = read_inkml(path)
        if not strokes or not label:
            drops["no_strokes_or_label"] += 1
            continue
        tokens = tokenize(label)
        if not tokens:
            drops["empty_label"] += 1
            continue
        if len(tokens) > args.max_tokens:
            drops["too_long"] += 1
            continue
        if vocab is not None:
            bad = [t for t in tokens if t not in vocab]
            if bad:
                oov.update(bad)
                if args.oov == "drop":
                    drops["oov_token"] += 1
                    continue
        digest = stroke_hash(strokes)
        if digest in exclude:
            drops["duplicate_of_train"] += 1
            continue
        clean = render(strokes, args.render_height, rng, False, 1.0)
        if clean.width / clean.height > args.max_aspect:
            drops["too_wide"] += 1
            continue
        seen.add(digest)
        text = " ".join(tokens)
        if text not in formula_index:
            formula_index[text] = len(formulas)
            formulas.append(text)
        idx = formula_index[text]
        n_copies = args.copies if split == "train" else 1
        for c in range(n_copies):
            img = clean if c == 0 else render(strokes, args.render_height, rng, True, args.strength)
            name = f"crohme_{split}_{n:06d}_{c}"
            img.save(img_dir / f"{name}.png")
            rows.append((idx, name))
    return rows, drops, oov, seen


def write_lists(out: Path, formulas, splits, args):
    (out / "im2latex_formulas.lst").write_text("\n".join(formulas) + "\n", encoding="utf-8")
    ext = ".png" if args.ext_in_list else ""
    for split, rows in splits.items():
        lines = [f"{idx + args.index_base} {name}{ext} basic" for idx, name in rows]
        (out / f"im2latex_{split}.lst").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_preview(out: Path, rows, img_dir: Path, count=12):
    tiles = []
    for _, name in rows[:count]:
        im = Image.open(img_dir / f"{name}.png")
        tiles.append(im.resize((max(1, round(im.width * 64 / im.height)), 64)))
    if not tiles:
        return
    sheet = Image.new("L", (max(t.width for t in tiles) + 8, 72 * len(tiles)), 255)
    for i, t in enumerate(tiles):
        sheet.paste(t, (4, 4 + 72 * i))
    sheet.save(out / "preview.png")
    print(f"wrote {out / 'preview.png'} (first {len(tiles)} training images at height 64)")


def verify(out: Path, max_tokens: int):
    sys.path.insert(0, str(Path.cwd()))
    from im2latex_baseline.dataset import load_split, read_formulas

    formulas = read_formulas(out / "im2latex_formulas.lst")
    for split in ("train", "validate"):
        examples, st = load_split(out, split, formulas, max_tokens)
        print(
            f"verify {split}: kept {st.kept}/{st.listed} too_long={st.too_long} "
            f"missing_image={st.missing_image} bad_index={st.bad_index} empty={st.empty}"
        )
        if st.listed and st.kept < st.listed:
            print("  -> some rows were rejected. Try --ext-in-list, --index-base, or check the image folder name.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-dir", nargs="+", required=True, help="Folder(s) of training .inkml files")
    p.add_argument("--val-dir", nargs="+", required=True, help="Folder(s) of validation .inkml files")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=None, help="Use its vocab and max_tokens to filter labels")
    p.add_argument("--oov", choices=("drop", "keep"), default="drop", help="Expressions with tokens outside the vocab")
    p.add_argument("--max-tokens", type=int, default=80)
    p.add_argument("--max-aspect", type=float, default=8.0, help="Drop crops wider than this times their height")
    p.add_argument("--copies", type=int, default=3, help="Train images per expression: 1 clean plus augmented ones")
    p.add_argument("--strength", type=float, default=1.0, help="Augmentation strength multiplier")
    p.add_argument("--render-height", type=int, default=256)
    p.add_argument("--image-dir", default="formula_images")
    p.add_argument("--ext-in-list", action="store_true", help="Write .png in the split .lst files")
    p.add_argument("--index-base", type=int, default=0, help="Formula index base used in the split .lst files")
    p.add_argument("--seed", type=int, default=441)
    p.add_argument("--verify", action="store_true", help="Load the output with the repo's own load_split")
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()

    vocab = None
    if args.checkpoint is not None:
        vocab, args.max_tokens = load_vocab(args.checkpoint)
        print(f"vocab {len(vocab)} tokens, max_tokens {args.max_tokens} from {args.checkpoint}")

    out = args.out.expanduser()
    img_dir = out / args.image_dir
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    formulas, formula_index = [], {}

    train_files, val_files = find_inkml(args.train_dir), find_inkml(args.val_dir)
    print(f"found {len(train_files)} train and {len(val_files)} validation .inkml files")

    results = {}
    train_hashes: set[str] = set()
    for split, files in (("train", train_files), ("validate", val_files)):
        rows, drops, oov, seen = build_split(
            split, files, args, vocab, rng, formulas, formula_index,
            train_hashes if split == "validate" else set(), img_dir,
        )
        if split == "train":
            train_hashes = seen
        results[split] = rows
        n_expr = len({r[1].rsplit("_", 1)[0] for r in rows})
        print(f"{split}: {n_expr} expressions, {len(rows)} images | dropped {dict(drops) or 0}")
        if oov:
            print(f"  most common out-of-vocab tokens: {oov.most_common(15)}")

    write_lists(out, formulas, results, args)
    print(f"wrote {len(formulas)} formulas and lists under {out}")
    if args.preview:
        make_preview(out, results["train"], img_dir)
    if args.verify:
        verify(out, args.max_tokens)


if __name__ == "__main__":
    main()
