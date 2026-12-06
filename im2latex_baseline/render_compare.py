"""Separate notation differences from formulas that render differently.

Token exact match fails when two LaTeX strings differ, including pairs that
draw the same ink. This run first rewrites only the differences that do not
change the rendered math: command aliases, a brace around one script token,
and a redundant outer group. Dropping \\left and \\right is reported on its
own, because those commands can change delimiter size.

A sample of the remaining pairs is rendered twice with the same TeX engine.
The ink overlap of those two images is a check on the rewrite rules, not a
replacement for looking at the pictures.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from im2latex_baseline.checkpoint import load_checkpoint
from im2latex_baseline.dataset import (
    Im2LatexDataset,
    default_data_root,
    load_split,
    make_collate,
    open_image_cache,
    read_formulas,
    resolve_data_root,
    select_subset,
)
from im2latex_baseline.metrics import score_pair
from im2latex_baseline.vocab import content_tokens, tokenize_latex

# Commands that select the same glyph. The value is the form used for comparison.
ALIASES = {
    r"\rightarrow": r"\to",
    r"\leftarrow": r"\gets",
    r"\leq": r"\le",
    r"\geq": r"\ge",
    r"\neq": r"\ne",
    r"\lbrace": r"\{",
    r"\rbrace": r"\}",
    r"\vert": "|",
    r"\lvert": "|",
    r"\rvert": "|",
    r"\Vert": r"\|",
    r"\lVert": r"\|",
    r"\rVert": r"\|",
}
# These commands use the surrounding braces as the fraction scope.
SCOPE_COMMANDS = {r"\over", r"\choose", r"\atop", r"\above"}
SAMPLE_PLAN = (
    ("alias", 30),
    ("optional_brace", 30),
    ("left_right", 30),
    ("script", 40),
    ("frac_or_brace", 40),
    ("other", 20),
)
INK_HEIGHT = 96
EQUIVALENT_IOU = 0.90
DIFFERENT_IOU = 0.70


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare rendered formulas with their references")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/hybrid_d/model-step50000.pt"))
    parser.add_argument("--data-root", type=Path, default=default_data_root())
    parser.add_argument("--split", choices=("validate", "test", "train"), default="validate")
    parser.add_argument("--limit", type=int, default=0, help="Decode the first N formulas. 0 uses the whole split.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=441)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/hybrid_d/render_compare.json"))
    parser.add_argument(
        "--from-json",
        type=Path,
        default=None,
        help="Render the sample already stored in a report. Does not decode the model again.",
    )
    parser.add_argument(
        "--review",
        type=Path,
        default=None,
        help="Print the script pairs and the high-IoU residual pairs from a finished report.",
    )
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args()


def content(formula: str) -> tuple[str, ...]:
    return tuple(content_tokens(tokenize_latex(formula)))


def apply_aliases(tokens: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(ALIASES.get(token, token) for token in tokens)


def strip_script_braces(tokens: tuple[str, ...]) -> tuple[str, ...]:
    """Turn ^{2} into ^2. Leave ^{10} alone, because ^10 is only a superscript 1."""
    current = tokens
    changed = True
    while changed:
        changed = False
        output: list[str] = []
        index = 0
        while index < len(current):
            if (
                index + 3 < len(current)
                and current[index] in ("^", "_")
                and current[index + 1] == "{"
                and current[index + 3] == "}"
                and current[index + 2] not in ("{", "}")
            ):
                output.extend((current[index], current[index + 2]))
                index += 4
                changed = True
                continue
            output.append(current[index])
            index += 1
        current = tuple(output)
    return current


def _outer_group(tokens: tuple[str, ...]) -> bool:
    if len(tokens) < 2 or tokens[0] != "{" or any(token in SCOPE_COMMANDS for token in tokens):
        return False
    depth = 0
    for index, token in enumerate(tokens):
        if token == "{":
            depth += 1
        elif token == "}":
            depth -= 1
            if depth == 0:
                return index == len(tokens) - 1
            if depth < 0:
                return False
    return False


def strip_outer_groups(tokens: tuple[str, ...]) -> tuple[str, ...]:
    """Remove a brace pair wrapped around the whole formula when it is not a fraction scope."""
    current = tokens
    while _outer_group(current):
        current = current[1:-1]
    return current


def strip_left_right(tokens: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(token for token in tokens if token not in (r"\left", r"\right"))


def strict_form(tokens: tuple[str, ...]) -> tuple[str, ...]:
    return strip_outer_groups(strip_script_braces(apply_aliases(tokens)))


def sizing_form(tokens: tuple[str, ...]) -> tuple[str, ...]:
    return strip_left_right(strict_form(tokens))


def script_conflict(reference: tuple[str, ...], prediction: tuple[str, ...]) -> bool:
    """True when the only remaining difference is ^ versus _."""
    def scrub(tokens: tuple[str, ...]) -> tuple[str, ...]:
        return tuple("^" if token in ("^", "_") else token for token in tokens)

    return reference != prediction and scrub(reference) == scrub(prediction)


def classify(reference: str, prediction: str) -> str:
    """Name the first rewrite that makes the two formulas agree, or the leftover disagreement."""
    if score_pair(reference, prediction)["token_exact"]:
        return "token_exact"
    reference_tokens = content(reference)
    prediction_tokens = content(prediction)
    if apply_aliases(reference_tokens) == apply_aliases(prediction_tokens):
        return "alias"
    reference_strict = strict_form(reference_tokens)
    prediction_strict = strict_form(prediction_tokens)
    if reference_strict == prediction_strict:
        return "optional_brace"
    if sizing_form(reference_tokens) == sizing_form(prediction_tokens):
        return "left_right"
    if script_conflict(reference_strict, prediction_strict):
        return "script"
    interesting = {"{", "}", r"\frac", r"\over", r"\mbox"}
    if any(token in interesting for token in reference_strict + prediction_strict):
        return "frac_or_brace"
    return "other"


def crop_ink(mask: np.ndarray) -> np.ndarray:
    rows, columns = np.where(mask)
    if len(rows) == 0:
        return mask
    return mask[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]


def scale_to_height(mask: np.ndarray, height: int) -> np.ndarray:
    if mask.size == 0 or mask.shape[0] == 0:
        return np.zeros((height, 1), dtype=bool)
    new_width = max(1, int(round(mask.shape[1] * height / mask.shape[0])))
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    resized = image.resize((new_width, height), Image.Resampling.NEAREST)
    return np.asarray(resized) > 127


def ink_iou(reference: np.ndarray, prediction: np.ndarray, height: int = INK_HEIGHT) -> float:
    """Overlap of dark pixels after each image is cropped and scaled to one height.

    Identical ink scores 1. A superscript and a subscript survive this scaling
    as different pictures, because one sits at the top of its crop and the other
    sits at the bottom.
    """
    reference_ink = scale_to_height(crop_ink(reference), height)
    prediction_ink = scale_to_height(crop_ink(prediction), height)
    width = max(reference_ink.shape[1], prediction_ink.shape[1], 1)
    reference_canvas = _center(reference_ink, height, width)
    prediction_canvas = _center(prediction_ink, height, width)
    union = np.logical_or(reference_canvas, prediction_canvas).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(reference_canvas, prediction_canvas).sum() / union)


def _center(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    canvas = np.zeros((height, width), dtype=bool)
    mask_height, mask_width = mask.shape
    top = max(0, (height - mask_height) // 2)
    left = max(0, (width - mask_width) // 2)
    used_height = min(mask_height, height)
    used_width = min(mask_width, width)
    canvas[top : top + used_height, left : left + used_width] = mask[:used_height, :used_width]
    return canvas


def load_ink(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"))
    return gray < 200


def suggest_label(iou: float) -> str:
    if iou >= EQUIVALENT_IOU:
        return "likely_equivalent"
    if iou <= DIFFERENT_IOU:
        return "likely_different"
    return "review"


def _tex_source(formula: str) -> str:
    return (
        r"\documentclass[preview,border=2pt]{standalone}" "\n"
        r"\usepackage{amsmath,amssymb}" "\n"
        r"\begin{document}" "\n"
        r"$\displaystyle " + formula + "$\n"
        r"\end{document}" "\n"
    )


def find_pdf_png() -> str | None:
    """Return a PDF-to-PNG tool. PyMuPDF is preferred because the lab venv already has it."""
    try:
        import pymupdf  # noqa: F401
        return "pymupdf"
    except ImportError:
        try:
            import fitz  # noqa: F401
            return "pymupdf"
        except ImportError:
            pass
    for name in ("pdftoppm", "pdftocairo", "gs"):
        if shutil.which(name):
            return name
    return None


def _pymupdf():
    try:
        import pymupdf
        return pymupdf
    except ImportError:
        import fitz
        return fitz


def _convert_pdf(name: str, work: Path) -> tuple[bool, str]:
    if name == "pymupdf":
        try:
            library = _pymupdf()
            document = library.open(work / "formula.pdf")
            if document.page_count < 1:
                document.close()
                return False, "pymupdf found no page"
            page = document[0]
            pixmap = page.get_pixmap(dpi=160, alpha=False)
            pixmap.save(work / "formula.png")
            document.close()
        except Exception as error:
            return False, f"pymupdf failed: {error}"[:180]
        if not (work / "formula.png").is_file():
            return False, "pymupdf failed"
        return True, "ok"
    binary = shutil.which(name)
    if not binary:
        return False, f"{name} is not on PATH"
    if name in ("pdftoppm", "pdftocairo"):
        command = [binary, "-png", "-singlefile", "-r", "160", "formula.pdf", "formula"]
    else:
        command = [
            binary,
            "-dSAFER",
            "-dBATCH",
            "-dNOPAUSE",
            "-sDEVICE=png16m",
            "-r160",
            "-o",
            "formula.png",
            "formula.pdf",
        ]
    try:
        converted = subprocess.run(
            command,
            cwd=work,
            check=False,
            capture_output=True,
            timeout=20,
            text=True,
        )
    except subprocess.TimeoutExpired:
        return False, f"{name} timed out"
    rendered = work / "formula.png"
    if converted.returncode != 0 or not rendered.is_file():
        return False, f"{name} failed"
    return True, "ok"


def render_formula(formula: str, destination: Path, pdflatex: str, pdf_png: str) -> tuple[bool, str]:
    """Render one formula. The return is success and a short reason."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="formula-") as temporary:
        work = Path(temporary)
        source = work / "formula.tex"
        source.write_text(_tex_source(formula), encoding="utf-8")
        try:
            compiled = subprocess.run(
                [pdflatex, "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", "formula.tex"],
                cwd=work,
                check=False,
                capture_output=True,
                timeout=20,
                text=True,
            )
        except subprocess.TimeoutExpired:
            return False, "pdflatex timed out"
        if compiled.returncode != 0 or not (work / "formula.pdf").is_file():
            tail = (compiled.stdout or "").strip().splitlines()
            reason = tail[-1] if tail else "pdflatex failed"
            return False, reason[:180]
        converted, reason = _convert_pdf(pdf_png, work)
        if not converted:
            return False, reason
        shutil.copyfile(work / "formula.png", destination)
    return True, "ok"


def side_by_side(reference: Path, prediction: Path, destination: Path) -> None:
    with Image.open(reference) as ref_image, Image.open(prediction) as pred_image:
        ref_rgb = ref_image.convert("RGB")
        pred_rgb = pred_image.convert("RGB")
    gap = 8
    width = max(ref_rgb.width, pred_rgb.width)
    height = ref_rgb.height + pred_rgb.height + gap + 28
    canvas = Image.new("RGB", (width + 8, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 2), "reference", fill="black")
    canvas.paste(ref_rgb, (4, 16))
    prediction_top = 16 + ref_rgb.height + gap
    draw.text((4, prediction_top), "prediction", fill="black")
    canvas.paste(pred_rgb, (4, prediction_top + 14))
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def choose_samples(rows: list[dict], seed: int) -> list[dict]:
    generator = np.random.default_rng(seed)
    chosen: list[dict] = []
    for group, count in SAMPLE_PLAN:
        pool = [row for row in rows if row["group"] == group]
        if not pool:
            continue
        take = min(count, len(pool))
        indices = generator.choice(len(pool), size=take, replace=False)
        for index in np.atleast_1d(indices):
            chosen.append(pool[int(index)])
    return chosen


def summarize_groups(rows: list[dict]) -> dict[str, dict[str, float | int]]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["group"]] = counts.get(row["group"], 0) + 1
    total = max(len(rows), 1)
    return {name: {"n": count, "share": count / total} for name, count in sorted(counts.items())}


def format_report(payload: dict) -> str:
    groups = payload["groups"]
    order = (
        "token_exact",
        "alias",
        "optional_brace",
        "left_right",
        "script",
        "frac_or_brace",
        "other",
    )
    lines = [
        f"checkpoint {payload['checkpoint']}",
        f"split {payload['split']} n={payload['n']}",
        "Alias rewrites commands that draw the same glyph, such as \\rightarrow and \\to.",
        "Optional braces rewrite ^{2} to ^2 and remove a redundant outer group.",
        "A group that contains \\over is kept. ^{10} is kept, because ^10 is a different formula.",
        "\\left and \\right are a separate row. They often draw the same delimiter, and they can also change its size.",
        "",
        f"{'group':<16} {'n':>7} {'share':>8}",
    ]
    for name in order:
        row = groups.get(name, {"n": 0, "share": 0.0})
        lines.append(f"{name:<16} {row['n']:>7} {row['share'] * 100:>7.2f}%")
    recovered = groups.get("alias", {"n": 0})["n"] + groups.get("optional_brace", {"n": 0})["n"]
    failures = max(payload["n"] - groups.get("token_exact", {"n": 0})["n"], 1)
    lines.extend(
        [
            "",
            (
                f"strict notation matches {recovered} formulas "
                f"({recovered / payload['n'] * 100:.2f}% of the split, "
                f"{recovered / failures * 100:.2f}% of token-exact failures)"
            ),
            "These matches are rewrites, not a rendered proof. The sample below is that proof.",
        ]
    )
    rendered = payload.get("rendered")
    if not rendered:
        lines.extend(["", f"rendering skipped: {payload.get('render_skip', 'no sample')}"])
        return "\n".join(lines)
    lines.extend(
        [
            "",
            f"rendered {rendered['n']} sampled formulas",
            "IoU is the overlap of dark pixels after both crops are scaled to the same height.",
            f"IoU >= {EQUIVALENT_IOU:.2f} is labeled likely equivalent. IoU <= {DIFFERENT_IOU:.2f} is labeled likely different.",
            "The middle band is left for the saved pictures.",
            "",
            f"{'sample':<16} {'n':>5} {'both':>6} {'ref bad':>8} {'pred bad':>9} {'mean iou':>9} {'equivalent':>11} {'different':>10}",
        ]
    )
    for name, _count in SAMPLE_PLAN:
        row = rendered["by_group"].get(name)
        if not row:
            continue
        lines.append(
            f"{name:<16} {row['n']:>5} {row['both_rendered']:>6} {row['reference_failed']:>8} "
            f"{row['prediction_failed']:>9} {row['mean_iou']:>9.3f} {row['likely_equivalent']:>11} "
            f"{row['likely_different']:>10}"
        )
    lines.append(f"pictures {payload['picture_dir']}")
    return "\n".join(lines)


def decode_pairs(args: argparse.Namespace) -> tuple[list[dict], dict]:
    if not args.checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")
    args.data_root = resolve_data_root(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, config, checkpoint = load_checkpoint(args.checkpoint, device)
    model.eval()
    formulas = read_formulas(args.data_root / "im2latex_formulas.lst")
    examples, stats = load_split(args.data_root, args.split, formulas, int(config["max_tokens"]))
    print(
        f"{args.split} kept {stats.kept}/{stats.listed} "
        f"(too_long={stats.too_long}, missing={stats.missing_image})"
    )
    if args.limit > 0:
        examples = select_subset(examples, args.limit, args.seed, shuffle=False)
    if not examples:
        raise SystemExit("No examples to decode.")
    images, widths = open_image_cache(
        examples,
        args.data_root,
        int(config["height"]),
        int(config["max_width"]),
        args.num_workers,
    )
    loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "collate_fn": make_collate(vocab.pad),
        "pin_memory": device.type == "cuda",
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4
        loader_kwargs["multiprocessing_context"] = "spawn"
    loader = torch.utils.data.DataLoader(Im2LatexDataset(examples, vocab, images, widths), **loader_kwargs)
    rows: list[dict] = []
    seen = 0
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            generated = model.generate(
                batch["images"].to(device, non_blocking=True),
                batch["widths"].to(device, non_blocking=True),
                int(config["bos_id"]),
                int(config["eos_id"]),
                int(config["max_tokens"]),
            )
            for row, reference in enumerate(batch["formulas"]):
                prediction = vocab.detokenize(generated[row].tolist())
                reference = str(reference)
                rows.append(
                    {
                        "reference": reference,
                        "prediction": prediction,
                        "group": classify(reference, prediction),
                    }
                )
            seen += len(batch["formulas"])
            if batch_index % 20 == 0 or batch_index == len(loader):
                print(f"decoded {seen}/{len(loader.dataset)}", flush=True)
    meta = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "step": int(checkpoint.get("step", -1)),
        "n": len(rows),
    }
    return rows, meta


def render_sample(samples: list[dict], picture_dir: Path) -> dict:
    pdflatex = shutil.which("pdflatex")
    pdf_png = find_pdf_png()
    if not pdflatex or pdf_png is None:
        missing = "pdflatex" if not pdflatex else "pymupdf, pdftoppm, pdftocairo, or gs"
        return {"skipped": missing}
    by_group: dict[str, dict[str, float]] = {}
    rendered_rows = []
    for index, sample in enumerate(samples):
        group_dir = picture_dir / f"{index:03d}_{sample['group']}"
        reference_path = group_dir / "reference.png"
        prediction_path = group_dir / "prediction.png"
        reference_ok, reference_reason = render_formula(sample["reference"], reference_path, pdflatex, pdf_png)
        prediction_ok, prediction_reason = render_formula(sample["prediction"], prediction_path, pdflatex, pdf_png)
        record = {
            "group": sample["group"],
            "reference": sample["reference"],
            "prediction": sample["prediction"],
            "reference_rendered": reference_ok,
            "prediction_rendered": prediction_ok,
            "reference_reason": reference_reason,
            "prediction_reason": prediction_reason,
            "directory": str(group_dir),
        }
        if reference_ok and prediction_ok:
            score = ink_iou(load_ink(reference_path), load_ink(prediction_path))
            record["iou"] = round(score, 4)
            record["label"] = suggest_label(score)
            side_by_side(reference_path, prediction_path, group_dir / "pair.png")
        elif not reference_ok and not prediction_ok:
            record["label"] = "both_failed"
        elif not reference_ok:
            record["label"] = "reference_failed"
        else:
            record["label"] = "prediction_failed"
        rendered_rows.append(record)
        if (index + 1) % 10 == 0 or index + 1 == len(samples):
            print(f"rendered {index + 1}/{len(samples)}", flush=True)
    for group, _count in SAMPLE_PLAN:
        members = [row for row in rendered_rows if row["group"] == group]
        compared = [row for row in members if "iou" in row]
        by_group[group] = {
            "n": len(members),
            "both_rendered": len(compared),
            "reference_failed": sum(row["label"] == "reference_failed" or row["label"] == "both_failed" for row in members),
            "prediction_failed": sum(row["label"] == "prediction_failed" or row["label"] == "both_failed" for row in members),
            "mean_iou": float(np.mean([row["iou"] for row in compared])) if compared else 0.0,
            "likely_equivalent": sum(row.get("label") == "likely_equivalent" for row in members),
            "likely_different": sum(row.get("label") == "likely_different" for row in members),
            "review": sum(row.get("label") == "review" for row in members),
        }
    return {"n": len(rendered_rows), "by_group": by_group, "samples": rendered_rows, "skipped": ""}


def run_comparison(args: argparse.Namespace) -> dict:
    rows, meta = decode_pairs(args)
    payload = {
        **meta,
        "groups": summarize_groups(rows),
        "picture_dir": str(args.output.parent / "render_review"),
    }
    samples = choose_samples(rows, args.seed)
    picture_dir = args.output.parent / "render_review"
    rendered = render_sample(samples, picture_dir)
    if rendered.get("skipped"):
        payload["render_skip"] = f"{rendered['skipped']} is not on PATH"
        payload["sample_formulas"] = samples
    else:
        payload["rendered"] = rendered
    return payload


def self_check() -> None:
    assert classify(r"a \rightarrow b", r"a \to b") == "alias"
    assert classify(r"x^{2}", r"x^2") == "optional_brace"
    assert classify(r"x^{10}", r"x^10") == "other" or classify(r"x^{10}", r"x^10") == "frac_or_brace"
    assert classify(r"{\frac{a}{b}}", r"\frac{a}{b}") == "optional_brace"
    assert classify(r"{a \over b}", r"a \over b") != "optional_brace"
    assert classify(r"\left( x \right)", r"( x )") == "left_right"
    assert classify(r"x^{2}", r"x_{2}") == "script"
    assert classify(r"x^2", r"x_2") == "script"
    assert classify(r"x^2", r"x^2") == "token_exact"
    superscript = np.zeros((30, 16), dtype=bool)
    superscript[12:22, 1:6] = True
    superscript[1:7, 6:10] = True
    subscript = np.zeros((30, 16), dtype=bool)
    subscript[8:18, 1:6] = True
    subscript[22:28, 6:10] = True
    assert ink_iou(superscript, superscript) == 1.0
    assert ink_iou(superscript, subscript) < 0.85
    assert "replace: ^ -> _" in token_diff("x^2", "x_2")
    assert suggest_label(0.95) == "likely_equivalent"
    assert suggest_label(0.50) == "likely_different"
    assert suggest_label(0.80) == "review"
    if find_pdf_png() == "pymupdf":
        library = _pymupdf()
        with tempfile.TemporaryDirectory(prefix="formula-") as temporary:
            work = Path(temporary)
            document = library.open()
            page = document.new_page(width=72, height=36)
            page.insert_text((8, 24), "x")
            document.save(work / "formula.pdf")
            document.close()
            converted, reason = _convert_pdf("pymupdf", work)
            assert converted, reason
            assert (work / "formula.png").is_file()
    print("self-check ok")


def render_from_report(path: Path) -> dict:
    """Render the sample stored by an earlier run. The model is not decoded again."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = payload.get("sample_formulas")
    if not samples and payload.get("rendered"):
        samples = payload["rendered"].get("samples")
    if not samples:
        raise SystemExit(f"no saved sample in {path}")
    picture_dir = path.parent / "render_review"
    rendered = render_sample(samples, picture_dir)
    payload["picture_dir"] = str(picture_dir)
    if rendered.get("skipped"):
        payload["render_skip"] = f"{rendered['skipped']} is not on PATH"
    else:
        payload.pop("render_skip", None)
        payload.pop("sample_formulas", None)
        payload["rendered"] = rendered
    return payload


def token_diff(reference: str, prediction: str) -> str:
    """Content-token edits. Equal tokens are omitted."""
    reference_tokens = content(reference)
    prediction_tokens = content(prediction)
    matcher = SequenceMatcher(a=reference_tokens, b=prediction_tokens, autojunk=False)
    parts = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        left = " ".join(reference_tokens[i1:i2]) or "∅"
        right = " ".join(prediction_tokens[j1:j2]) or "∅"
        parts.append(f"{tag}: {left} -> {right}")
    return "\n".join(parts) if parts else "(no content-token difference)"


def format_review(path: Path) -> str:
    """List the pairs whose pictures decide whether high IoU means the same formula."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = (payload.get("rendered") or {}).get("samples")
    if not samples:
        raise SystemExit(f"no rendered samples in {path}")
    chosen = []
    for row in samples:
        iou = row.get("iou")
        if row.get("group") == "script" or (
            row.get("group") in ("frac_or_brace", "other") and iou is not None and iou >= EQUIVALENT_IOU
        ):
            chosen.append(row)
    lines = [
        f"review {len(chosen)} pairs from {path}",
        "script: every rendered pair, including IoU 1.000.",
        "frac_or_brace and other: IoU >= 0.90 only.",
        "A digit, letter, ^, or _ change in the diff is a candidate mathematical error.",
        "Braces, command aliases, and sizing commands need the pair.png.",
        "",
    ]
    for index, row in enumerate(chosen, start=1):
        lines.extend(
            [
                f"#{index} {row.get('group')} iou={row.get('iou')} {row.get('directory')}",
                f"REF  {row.get('reference')}",
                f"PRED {row.get('prediction')}",
                token_diff(str(row.get("reference", "")), str(row.get("prediction", ""))),
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    args = parse_args()
    if args.self_check:
        self_check()
        return
    if args.review is not None:
        print(format_review(args.review), end="")
        return
    if args.from_json is not None:
        payload = render_from_report(args.from_json)
        if args.output == Path("checkpoints/hybrid_d/render_compare.json"):
            args.output = args.from_json
    else:
        payload = run_comparison(args)
    report = format_report(payload)
    print(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    text_path = args.output.with_suffix(".txt")
    text_path.write_text(report + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    print(f"wrote {text_path}")


if __name__ == "__main__":
    main()
