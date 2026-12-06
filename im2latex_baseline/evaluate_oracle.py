"""Oracle accuracy of the Beam 10 candidates.

The reported Beam 10 score keeps only the highest-scoring hypothesis. This
run keeps all ten survivors and asks whether any of them matches the
reference. A large gap means the correct sequence was generated and then
ranked below a wrong one. A gap of about zero means the correct sequence
was not in the beam.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from im2latex_baseline.beam_search import beam_candidates
from im2latex_baseline.checkpoint import load_checkpoint
from im2latex_baseline.dataset import (
    Im2LatexDataset,
    default_data_root,
    load_split,
    open_image_cache,
    read_formulas,
    resolve_data_root,
    select_subset,
)
from im2latex_baseline.diagnose_decode import content_length, make_loader
from im2latex_baseline.metrics import score_pair

BEAM_SIZE = 10
LENGTH_ALPHA = 0.0
PUBLISHED_BEAM10_TOKEN_EXACT = 0.218704
LENGTH_BINS = ("1-10", "11-20", "21-40", "41+")
RANK_BINS = ("1", "2", "3", "4-5", "6-10")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Oracle accuracy among Beam 10 candidates")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/hybrid_d/model-step50000.pt"))
    parser.add_argument("--data-root", type=Path, default=default_data_root())
    parser.add_argument("--split", choices=("validate", "test", "train"), default="validate")
    parser.add_argument("--limit", type=int, default=0, help="First N formulas. 0 uses the whole split.")
    parser.add_argument("--batch-size", type=int, default=8, help="Images per step. Each image is expanded by the beam width.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=441)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/hybrid_d/oracle_beam.json"))
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args()


def length_bin(length: int) -> str:
    if length <= 10:
        return "1-10"
    if length <= 20:
        return "11-20"
    if length <= 40:
        return "21-40"
    return "41+"


def rank_bin(rank: int) -> str:
    if rank <= 1:
        return "1"
    if rank == 2:
        return "2"
    if rank == 3:
        return "3"
    if rank <= 5:
        return "4-5"
    return "6-10"


def unique_hypotheses(hypotheses: list[tuple[list[int], float]]) -> list[list[int]]:
    """Drop later copies of a sequence the beam kept more than once."""
    seen: set[tuple[int, ...]] = set()
    unique: list[list[int]] = []
    for ids, _score in hypotheses:
        key = tuple(ids)
        if key in seen:
            continue
        seen.add(key)
        unique.append(ids)
    return unique


class OracleTally:
    def __init__(self) -> None:
        self.n = 0
        self.top_token = 0
        self.top_string = 0
        self.oracle_token = 0
        self.oracle_string = 0
        self.recovered = 0
        self.top_edit = 0.0
        self.best_edit = 0.0
        self.unique = 0
        self.ranks = {name: 0 for name in RANK_BINS}
        self.absent = 0
        self.bins = {
            name: {"n": 0, "top_token": 0, "oracle_token": 0, "recovered": 0}
            for name in LENGTH_BINS
        }

    def add(self, reference: str, hypotheses: list[str], reference_content: int) -> None:
        scored = [score_pair(reference, hypothesis) for hypothesis in hypotheses]
        top = scored[0]
        oracle_token = any(item["token_exact"] for item in scored)
        oracle_string = any(item["exact"] for item in scored)
        recovered = oracle_token and not top["token_exact"]
        best_edit = min(float(item["edit_distance"]) for item in scored)
        self.n += 1
        self.top_token += int(top["token_exact"])
        self.top_string += int(top["exact"])
        self.oracle_token += int(oracle_token)
        self.oracle_string += int(oracle_string)
        self.recovered += int(recovered)
        self.top_edit += float(top["edit_distance"])
        self.best_edit += best_edit
        self.unique += len(hypotheses)
        rank = next((index + 1 for index, item in enumerate(scored) if item["token_exact"]), None)
        if rank is None:
            self.absent += 1
        else:
            self.ranks[rank_bin(rank)] += 1
        bucket = self.bins[length_bin(reference_content)]
        bucket["n"] += 1
        bucket["top_token"] += int(top["token_exact"])
        bucket["oracle_token"] += int(oracle_token)
        bucket["recovered"] += int(recovered)

    def to_dict(self) -> dict:
        n = max(self.n, 1)
        return {
            "n": self.n,
            "top1_token_exact": self.top_token / n if self.n else 0.0,
            "top1_string_exact": self.top_string / n if self.n else 0.0,
            "oracle_token_exact": self.oracle_token / n if self.n else 0.0,
            "oracle_string_exact": self.oracle_string / n if self.n else 0.0,
            "recovered_by_oracle": self.recovered / n if self.n else 0.0,
            "mean_top1_edit": self.top_edit / n if self.n else 0.0,
            "mean_best_edit": self.best_edit / n if self.n else 0.0,
            "mean_unique_candidates": self.unique / n if self.n else 0.0,
            "token_exact_rank": {name: self.ranks[name] for name in RANK_BINS},
            "token_exact_absent": self.absent,
            "by_reference_length": {
                name: {
                    "n": bucket["n"],
                    "top1_token_exact": bucket["top_token"] / bucket["n"] if bucket["n"] else 0.0,
                    "oracle_token_exact": bucket["oracle_token"] / bucket["n"] if bucket["n"] else 0.0,
                    "recovered_by_oracle": bucket["recovered"] / bucket["n"] if bucket["n"] else 0.0,
                }
                for name, bucket in self.bins.items()
            },
        }


def format_report(payload: dict) -> str:
    summary = payload["overall"]
    gap = summary["oracle_token_exact"] - summary["top1_token_exact"]
    lines = [
        f"checkpoint {payload['checkpoint']}",
        f"split {payload['split']} n={payload['n']} step {payload['step']} beam {payload['beam_size']} alpha {payload['length_alpha']}",
        "Top-1 is the hypothesis with the best score, the same choice as the Beam 10 run.",
        "Oracle is 1 when any surviving candidate matches. Duplicate token sequences are counted once.",
        "Token exact ignores ordinary whitespace. String exact does not.",
        "Recovered means a lower-ranked candidate is token-exact and the top candidate is not.",
        "",
        f"top-1 token exact     {summary['top1_token_exact'] * 100:.4f}%",
        f"oracle token exact    {summary['oracle_token_exact'] * 100:.4f}%",
        f"gap                   {gap * 100:.4f} pp   ({summary['recovered_by_oracle'] * payload['n']:.0f} formulas)",
        f"top-1 string exact    {summary['top1_string_exact'] * 100:.4f}%",
        f"oracle string exact   {summary['oracle_string_exact'] * 100:.4f}%",
        f"mean edit top-1       {summary['mean_top1_edit']:.4f}",
        f"mean edit best in beam {summary['mean_best_edit']:.4f}",
        f"mean unique candidates {summary['mean_unique_candidates']:.2f}",
        "",
        f"published beam 10 token exact {PUBLISHED_BEAM10_TOKEN_EXACT * 100:.4f}%",
        "",
        "Rank of the first token-exact candidate",
    ]
    for name in RANK_BINS:
        count = summary["token_exact_rank"][name]
        lines.append(f"  rank {name:<4} {count}")
    lines.append(f"  absent   {summary['token_exact_absent']}")
    lines.extend(["", f"{'bin':<8} {'n':>6} {'top-1':>10} {'oracle':>10} {'recovered':>10}"])
    for name in LENGTH_BINS:
        bucket = summary["by_reference_length"][name]
        lines.append(
            f"{name:<8} {bucket['n']:>6} {bucket['top1_token_exact'] * 100:>9.2f}% "
            f"{bucket['oracle_token_exact'] * 100:>9.2f}% {bucket['recovered_by_oracle'] * 100:>9.2f}%"
        )
    return "\n".join(lines)


def run_evaluation(args: argparse.Namespace) -> dict:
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
        examples = select_subset(examples, args.limit, args.seed, shuffle=args.split == "train")
    if not examples:
        raise SystemExit("No examples to decode.")
    images, widths = open_image_cache(
        examples,
        args.data_root,
        int(config["height"]),
        int(config["max_width"]),
        args.num_workers,
    )
    dataset = Im2LatexDataset(examples, vocab, images, widths)
    loader = make_loader(dataset, args.batch_size, args.num_workers, vocab.pad, device.type == "cuda")
    tally = OracleTally()
    eos_id = vocab.eos
    bos_id = vocab.bos
    max_tokens = int(config["max_tokens"])
    seen = 0
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            batch_images = batch["images"].to(device, non_blocking=True)
            batch_widths = batch["widths"].to(device, non_blocking=True)
            memory, memory_pad = model.encode(batch_images, batch_widths)
            decoded = beam_candidates(
                model,
                memory,
                memory_pad,
                bos_id,
                eos_id,
                max_tokens,
                BEAM_SIZE,
                LENGTH_ALPHA,
            )
            for row, formula in enumerate(batch["formulas"]):
                formula = str(formula)
                hypotheses = [vocab.detokenize(ids) for ids in unique_hypotheses(decoded[row])]
                tally.add(formula, hypotheses, content_length(formula))
            seen += len(batch["formulas"])
            if batch_index % 10 == 0 or batch_index == len(loader):
                print(f"oracle beam {seen}/{len(loader.dataset)}", flush=True)
    return {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "step": int(checkpoint.get("step", -1)),
        "canvas": f"{int(config['height'])}x{int(config['max_width'])}",
        "max_tokens": max_tokens,
        "beam_size": BEAM_SIZE,
        "length_alpha": LENGTH_ALPHA,
        "n": seen,
        "published_beam10_token_exact": PUBLISHED_BEAM10_TOKEN_EXACT,
        "overall": tally.to_dict(),
    }


def self_check() -> None:
    tally = OracleTally()
    tally.add("x^2", ["x^2", "x_2"], 3)
    tally.add("x^2", ["x_2", "x^2"], 3)
    tally.add("x^2", ["x_2", "y^2"], 12)
    summary = tally.to_dict()
    assert summary["n"] == 3
    assert summary["top1_token_exact"] == 1 / 3
    assert summary["oracle_token_exact"] == 2 / 3
    assert summary["recovered_by_oracle"] == 1 / 3
    assert summary["token_exact_rank"]["1"] == 1
    assert summary["token_exact_rank"]["2"] == 1
    assert summary["token_exact_absent"] == 1
    assert unique_hypotheses([([1, 2], -1.0), ([1, 2], -2.0), ([3], -3.0)]) == [[1, 2], [3]]
    print("self-check ok")


def main() -> None:
    args = parse_args()
    if args.self_check:
        self_check()
        return
    payload = run_evaluation(args)
    report = format_report(payload)
    print(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    text_path = args.output.with_suffix(".txt")
    text_path.write_text(report + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    print(f"wrote {text_path}")


if __name__ == "__main__":
    main()
