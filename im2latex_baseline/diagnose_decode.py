"""Compare teacher forcing, greedy decoding, and shuffled images.

Teacher forcing feeds the correct LaTeX history and scores the next token.
Greedy decoding feeds the model's own predictions. The shuffled pass keeps the
LaTeX and assigns each formula a different validation image.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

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
from im2latex_baseline.vocab import Vocab, content_tokens, tokenize_latex

LAYOUT_MARKS = (
    r"\begin{array}",
    r"\begin{matrix}",
    r"\begin{pmatrix}",
    r"\begin{bmatrix}",
    r"\begin{vmatrix}",
    r"\begin{Bmatrix}",
    r"\begin{align}",
    r"\begin{cases}",
    r"\matrix",
    r"\pmatrix",
    r"\cases",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose decoding on one checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=default_data_root())
    parser.add_argument("--split", choices=("validate", "test", "train"), default="validate")
    parser.add_argument("--limit", type=int, default=0, help="First N formulas. 0 uses the whole split.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=441)
    parser.add_argument("--output", type=Path, default=Path("decode_diagnosis.json"))
    return parser.parse_args()


def is_layout(formula: str) -> bool:
    return any(mark in formula for mark in LAYOUT_MARKS)


def content_length(formula: str) -> int:
    return len(content_tokens(tokenize_latex(formula)))


def whitespace_ids(vocab: Vocab) -> set[int]:
    return {index for index, token in enumerate(vocab.itos) if token.strip() == ""}


def make_loader(dataset: Im2LatexDataset, batch_size: int, workers: int, pad_id: int, pin: bool) -> DataLoader:
    kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": workers,
        "collate_fn": make_collate(pad_id),
        "pin_memory": pin,
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 4
        kwargs["multiprocessing_context"] = "spawn"
    return DataLoader(dataset, **kwargs)


def teacher_forced(
    model,
    loader,
    device: torch.device,
    pad_id: int,
    space_ids: set[int],
    label: str = "teacher forcing",
) -> list[dict]:
    """Score every next token while the decoder sees the correct history."""
    rows: list[dict] = []
    model.eval()
    seen = 0
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            images = batch["images"].to(device, non_blocking=True)
            widths = batch["widths"].to(device, non_blocking=True)
            tgt_in = batch["tgt_in"].to(device, non_blocking=True)
            tgt_out = batch["tgt_out"].to(device, non_blocking=True)
            tgt_pad = batch["tgt_pad"].to(device, non_blocking=True)
            logits = model(images, widths, tgt_in, tgt_pad)
            predicted = logits.argmax(dim=-1)
            token_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                tgt_out.reshape(-1),
                ignore_index=pad_id,
                reduction="none",
            ).view_as(tgt_out)
            valid = tgt_out.ne(pad_id)
            content = valid.clone()
            for space_id in space_ids:
                content &= tgt_out.ne(space_id)
            match = predicted.eq(tgt_out) & valid
            content_match = predicted.eq(tgt_out) & content
            for row, formula in enumerate(batch["formulas"]):
                rows.append(
                    {
                        "formula": str(formula),
                        "layout": is_layout(str(formula)),
                        "tf_correct": int(match[row].sum()),
                        "tf_content_correct": int(content_match[row].sum()),
                        "tf_tokens": int(valid[row].sum()),
                        "tf_content_tokens": int(content[row].sum()),
                        "tf_nll": float(token_loss[row][valid[row]].sum()),
                    }
                )
            seen += len(batch["formulas"])
            if batch_index % 20 == 0 or batch_index == len(loader):
                print(f"{label} {seen}/{len(loader.dataset)}", flush=True)
    return rows


def run_greedy(
    model,
    loader,
    device: torch.device,
    vocab: Vocab,
    bos_id: int,
    eos_id: int,
    max_tokens: int,
    rows: list[dict],
) -> None:
    """Fill greedy edit distance and end-of-sequence behavior for each formula."""
    model.eval()
    cursor = 0
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            images = batch["images"].to(device, non_blocking=True)
            widths = batch["widths"].to(device, non_blocking=True)
            generated = model.generate(images, widths, bos_id, eos_id, max_tokens)
            for row, formula in enumerate(batch["formulas"]):
                formula = str(formula)
                ids = generated[row].tolist()
                truncated = eos_id not in ids
                prediction = vocab.detokenize(ids)
                scored = score_pair(formula, prediction)
                reference_len = content_length(formula)
                predicted_len = content_length(prediction)
                record = rows[cursor]
                if record["formula"] != formula:
                    raise RuntimeError("Greedy batch order does not match teacher forcing")
                record.update(
                    {
                        "edit": int(scored["edit_distance"]),
                        "normalized_edit": float(scored["normalized_edit"]),
                        "token_exact": bool(scored["token_exact"]),
                        "exact": bool(scored["exact"]),
                        "truncated": truncated,
                        "early_eos": (not truncated) and predicted_len < reference_len,
                        "severe_early_eos": (not truncated) and reference_len > 0 and predicted_len * 2 <= reference_len,
                        "reference_tokens": reference_len,
                        "predicted_tokens": predicted_len,
                    }
                )
                cursor += 1
            if batch_index % 20 == 0 or batch_index == len(loader):
                print(f"greedy {cursor}/{len(loader.dataset)}", flush=True)


def shuffled_teacher_forced(
    model,
    examples,
    images: np.ndarray,
    widths: np.ndarray,
    vocab: Vocab,
    device: torch.device,
    batch_size: int,
    workers: int,
    seed: int,
) -> dict[str, float | int]:
    """Pair each formula with a different image and repeat teacher forcing."""
    count = len(examples)
    permutation = np.random.default_rng(seed).permutation(count)
    fixed_points = int(np.sum(permutation == np.arange(count)))
    shuffled_images = np.asarray(images[permutation])
    shuffled_widths = np.asarray(widths[permutation])
    dataset = Im2LatexDataset(examples, vocab, shuffled_images, shuffled_widths)
    loader = make_loader(dataset, batch_size, workers, vocab.pad, device.type == "cuda")
    rows = teacher_forced(model, loader, device, vocab.pad, whitespace_ids(vocab), "shuffled teacher forcing")
    tokens = sum(row["tf_tokens"] for row in rows)
    correct = sum(row["tf_correct"] for row in rows)
    nll = sum(row["tf_nll"] for row in rows)
    return {
        "loss": nll / max(tokens, 1),
        "next_token_accuracy": correct / max(tokens, 1),
        "tokens": tokens,
        "fixed_points": fixed_points,
        "seed": seed,
    }


def summarize_group(rows: list[dict]) -> dict[str, float | int]:
    count = len(rows)
    tokens = sum(row["tf_tokens"] for row in rows)
    content_tokens_n = sum(row["tf_content_tokens"] for row in rows)
    return {
        "n": count,
        "teacher_forced_next_token_accuracy": sum(row["tf_correct"] for row in rows) / max(tokens, 1),
        "teacher_forced_content_token_accuracy": sum(row["tf_content_correct"] for row in rows) / max(content_tokens_n, 1),
        "teacher_forced_loss": sum(row["tf_nll"] for row in rows) / max(tokens, 1),
        "teacher_forced_tokens": tokens,
        "greedy_exact_match": sum(row["exact"] for row in rows) / max(count, 1),
        "greedy_token_exact_match": sum(row["token_exact"] for row in rows) / max(count, 1),
        "greedy_mean_token_edit_distance": sum(row["edit"] for row in rows) / max(count, 1),
        "greedy_mean_normalized_edit_distance": sum(row["normalized_edit"] for row in rows) / max(count, 1),
        "truncation_rate": sum(row["truncated"] for row in rows) / max(count, 1),
        "early_eos_rate": sum(row["early_eos"] for row in rows) / max(count, 1),
        "severe_early_eos_rate": sum(row["severe_early_eos"] for row in rows) / max(count, 1),
        "mean_reference_tokens": sum(row["reference_tokens"] for row in rows) / max(count, 1),
        "mean_predicted_tokens": sum(row["predicted_tokens"] for row in rows) / max(count, 1),
    }


def format_report(payload: dict) -> str:
    overall = payload["overall"]
    shuffled = payload["shuffled_teacher_forced"]
    lines = [
        f"checkpoint {payload['checkpoint']}",
        f"split {payload['split']} n={overall['n']}",
        "Teacher-forced accuracy counts every training token, including spaces.",
        "Content-token accuracy and greedy edit distance ignore spaces.",
        "Early EOS means the model emitted EOS with fewer content tokens than the reference.",
        "Severe early EOS means that prediction is at most half as long as the reference.",
        "Truncation means greedy decoding used the full length without EOS.",
        (
            f"teacher-forced next-token accuracy {overall['teacher_forced_next_token_accuracy']:.4f} "
            f"content {overall['teacher_forced_content_token_accuracy']:.4f} "
            f"loss {overall['teacher_forced_loss']:.4f}"
        ),
        (
            f"greedy token exact {overall['greedy_token_exact_match']:.4f} "
            f"mean edit {overall['greedy_mean_token_edit_distance']:.2f} "
            f"edit/token {overall['greedy_mean_normalized_edit_distance']:.3f}"
        ),
        (
            f"shuffled teacher-forced loss {shuffled['loss']:.4f} "
            f"accuracy {shuffled['next_token_accuracy']:.4f} "
            f"real loss {overall['teacher_forced_loss']:.4f} "
            f"fixed points {shuffled['fixed_points']}"
        ),
        (
            f"truncation {overall['truncation_rate']:.4f} "
            f"early eos {overall['early_eos_rate']:.4f} "
            f"severe early eos {overall['severe_early_eos_rate']:.4f}"
        ),
    ]
    for name in ("layout", "other"):
        group = payload["by_group"][name]
        lines.append(
            f"{name} n={group['n']} "
            f"teacher {group['teacher_forced_next_token_accuracy']:.4f} "
            f"greedy edit {group['greedy_mean_token_edit_distance']:.2f} "
            f"edit/token {group['greedy_mean_normalized_edit_distance']:.3f} "
            f"truncation {group['truncation_rate']:.4f} "
            f"early eos {group['early_eos_rate']:.4f}"
        )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    args.data_root = resolve_data_root(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, config, _checkpoint = load_checkpoint(args.checkpoint, device)
    model.eval()
    formulas = read_formulas(args.data_root / "im2latex_formulas.lst")
    examples, stats = load_split(args.data_root, args.split, formulas, int(config["max_tokens"]))
    print(
        f"{args.split} kept {stats.kept}/{stats.listed} "
        f"(too_long={stats.too_long}, missing={stats.missing_image})"
    )
    if args.limit > 0:
        examples = select_subset(examples, args.limit, args.seed, shuffle=args.split == "train")
    if not examples:
        raise SystemExit("No examples to diagnose.")
    images, widths = open_image_cache(
        examples,
        args.data_root,
        int(config["height"]),
        int(config["max_width"]),
        args.num_workers,
    )
    dataset = Im2LatexDataset(examples, vocab, images, widths)
    loader = make_loader(dataset, args.batch_size, args.num_workers, vocab.pad, device.type == "cuda")
    rows = teacher_forced(model, loader, device, vocab.pad, whitespace_ids(vocab))
    run_greedy(
        model,
        loader,
        device,
        vocab,
        vocab.bos,
        vocab.eos,
        int(config["max_tokens"]),
        rows,
    )
    shuffled = shuffled_teacher_forced(
        model,
        examples,
        images,
        widths,
        vocab,
        device,
        args.batch_size,
        args.num_workers,
        args.seed,
    )
    overall = summarize_group(rows)
    payload = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "canvas": f"{int(config['height'])}x{int(config['max_width'])}",
        "max_tokens": int(config["max_tokens"]),
        "overall": overall,
        "shuffled_teacher_forced": shuffled,
        "by_group": {
            "layout": summarize_group([row for row in rows if row["layout"]]),
            "other": summarize_group([row for row in rows if not row["layout"]]),
        },
    }
    payload["shuffled_teacher_forced"]["loss_ratio_versus_real"] = shuffled["loss"] / max(overall["teacher_forced_loss"], 1e-8)
    report = format_report(payload)
    print(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
