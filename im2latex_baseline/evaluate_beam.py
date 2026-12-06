"""Beam search on one finished checkpoint.

Beam 1 uses the same argmax path as greedy decoding. It has to reproduce the
existing validation numbers before the wider beams mean anything. The length
penalty is applied every time the beam is pruned, so alpha 0.6 can keep a
longer prefix that a raw log-probability sum would drop.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from im2latex_baseline.beam_search import beam_candidates, beam_search, penalized_score, trim_at_eos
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

# Published greedy numbers for Hybrid D at step 50000 on the 6790-image
# validation split. Beam 1 is compared with these after the run.
GREEDY_TOKEN_EXACT = 0.214138
GREEDY_STRING_EXACT = 0.037997
GREEDY_MEAN_EDIT = 6.5119
CONFIGS = (
    ("beam1", 1, 0.0),
    ("beam3", 3, 0.0),
    ("beam5", 5, 0.0),
    ("beam10", 10, 0.0),
    ("beam5_lenpen", 5, 0.6),
)
LENGTH_BINS = ("1-10", "11-20", "21-40", "41+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Beam-search evaluation for one checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/hybrid_d/model-step50000.pt"))
    parser.add_argument("--data-root", type=Path, default=default_data_root())
    parser.add_argument("--split", choices=("validate", "test", "train"), default="validate")
    parser.add_argument("--limit", type=int, default=0, help="First N formulas. 0 uses the whole split.")
    parser.add_argument("--batch-size", type=int, default=8, help="Images per step. Each image is expanded by the beam width.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=441)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/hybrid_d/beam_search.json"))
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


class Tally:
    def __init__(self) -> None:
        self.n = 0
        self.string_exact = 0
        self.token_exact = 0
        self.edit = 0.0
        self.normalized_edit = 0.0
        self.reference_length = 0
        self.predicted_length = 0
        self.shorter = 0
        self.half_or_shorter = 0
        self.no_eos = 0
        self.raw_prediction = 0.0
        self.raw_reference = 0.0
        self.penalized_prediction = 0.0
        self.penalized_reference = 0.0
        self.reference_ranks_higher = 0
        self.bins = {name: Tally._blank() for name in LENGTH_BINS}

    @staticmethod
    def _blank() -> dict[str, float]:
        return {
            "n": 0,
            "string_exact": 0,
            "token_exact": 0,
            "edit": 0.0,
            "normalized_edit": 0.0,
            "reference_length": 0,
            "predicted_length": 0,
            "shorter": 0,
        }

    def add(
        self,
        scored: dict[str, float | int | bool],
        reference_content: int,
        predicted_content: int,
        emitted_eos: bool,
        raw_prediction: float,
        raw_reference: float,
        penalized_prediction: float,
        penalized_reference: float,
    ) -> None:
        self.n += 1
        self.string_exact += int(scored["exact"])
        self.token_exact += int(scored["token_exact"])
        self.edit += float(scored["edit_distance"])
        self.normalized_edit += float(scored["normalized_edit"])
        self.reference_length += reference_content
        self.predicted_length += predicted_content
        shorter = predicted_content < reference_content
        self.shorter += int(shorter)
        self.half_or_shorter += int(reference_content > 0 and predicted_content * 2 <= reference_content)
        self.no_eos += int(not emitted_eos)
        self.raw_prediction += raw_prediction
        self.raw_reference += raw_reference
        self.penalized_prediction += penalized_prediction
        self.penalized_reference += penalized_reference
        self.reference_ranks_higher += int(penalized_reference > penalized_prediction)
        bucket = self.bins[length_bin(reference_content)]
        bucket["n"] += 1
        bucket["string_exact"] += int(scored["exact"])
        bucket["token_exact"] += int(scored["token_exact"])
        bucket["edit"] += float(scored["edit_distance"])
        bucket["normalized_edit"] += float(scored["normalized_edit"])
        bucket["reference_length"] += reference_content
        bucket["predicted_length"] += predicted_content
        bucket["shorter"] += int(shorter)

    def to_dict(self) -> dict:
        def pack(n: int, string_exact: float, token_exact: float, edit: float, normalized: float, ref_len: float, pred_len: float, shorter: float) -> dict:
            denom = max(n, 1)
            return {
                "n": n,
                "string_exact": string_exact / denom if n else 0.0,
                "token_exact": token_exact / denom if n else 0.0,
                "mean_edit": edit / denom if n else 0.0,
                "mean_normalized_edit": normalized / denom if n else 0.0,
                "mean_reference_content_tokens": ref_len / denom if n else 0.0,
                "mean_predicted_content_tokens": pred_len / denom if n else 0.0,
                "shorter_than_reference": shorter / denom if n else 0.0,
            }

        overall = pack(
            self.n,
            self.string_exact,
            self.token_exact,
            self.edit,
            self.normalized_edit,
            self.reference_length,
            self.predicted_length,
            self.shorter,
        )
        overall["half_or_shorter"] = self.half_or_shorter / max(self.n, 1)
        overall["no_eos"] = self.no_eos / max(self.n, 1)
        overall["mean_raw_logprob_prediction"] = self.raw_prediction / max(self.n, 1)
        overall["mean_raw_logprob_reference"] = self.raw_reference / max(self.n, 1)
        overall["mean_penalized_logprob_prediction"] = self.penalized_prediction / max(self.n, 1)
        overall["mean_penalized_logprob_reference"] = self.penalized_reference / max(self.n, 1)
        overall["reference_outranks_prediction"] = self.reference_ranks_higher / max(self.n, 1)
        bins = {}
        for name in LENGTH_BINS:
            bucket = self.bins[name]
            bins[name] = pack(
                int(bucket["n"]),
                bucket["string_exact"],
                bucket["token_exact"],
                bucket["edit"],
                bucket["normalized_edit"],
                bucket["reference_length"],
                bucket["predicted_length"],
                bucket["shorter"],
            )
        return {"overall": overall, "by_reference_length": bins}


def reference_logprob(model, memory, memory_pad, tgt_in, tgt_out, tgt_pad, pad_id: int) -> list[float]:
    """Sum of gold-token log probabilities under the true history, including EOS."""
    logits = model.decode(memory, tgt_in, memory_pad, tgt_pad)
    log_probs = F.log_softmax(logits, dim=-1)
    token_log = log_probs.gather(-1, tgt_out.unsqueeze(-1)).squeeze(-1)
    valid = tgt_out.ne(pad_id)
    return token_log.masked_fill(~valid, 0).sum(dim=-1).tolist()


def format_report(payload: dict) -> str:
    lines = [
        f"checkpoint {payload['checkpoint']}",
        f"split {payload['split']} n={payload['n']} step {payload['step']} canvas {payload['canvas']}",
        "Length penalty: log P / ((5 + length) / 6) ** alpha. Alpha 0 keeps the raw sum.",
        "The penalty is applied each time the beam is pruned, and again when the winner is chosen.",
        "Length for the penalty counts generated tokens, including spaces and EOS.",
        "Length bins count content tokens only, the same tokens as token edit distance.",
        "reference_outranks_prediction is the fraction of formulas whose reference has a better penalized score than the beam's choice.",
        "Beam 1 has to match greedy decoding. The published Hybrid D greedy scores are listed beside it.",
        "",
        f"{'config':<16} {'width':>5} {'alpha':>5} {'token exact':>12} {'string exact':>13} {'mean edit':>10} {'norm edit':>10} {'shorter':>8} {'pred len':>8}",
    ]
    for name, _width, _alpha in CONFIGS:
        row = payload["configs"][name]
        overall = row["overall"]
        lines.append(
            f"{name:<16} {row['beam_size']:>5} {row['length_alpha']:>5.1f} "
            f"{overall['token_exact'] * 100:>11.4f}% {overall['string_exact'] * 100:>12.4f}% "
            f"{overall['mean_edit']:>10.4f} {overall['mean_normalized_edit']:>10.4f} "
            f"{overall['shorter_than_reference'] * 100:>7.2f}% {overall['mean_predicted_content_tokens']:>8.2f}"
        )
    beam1 = payload["configs"]["beam1"]["overall"]
    lines.extend(
        [
            "",
            (
                f"published greedy  token {GREEDY_TOKEN_EXACT * 100:.4f}%  "
                f"string {GREEDY_STRING_EXACT * 100:.4f}%  edit {GREEDY_MEAN_EDIT:.4f}"
            ),
            (
                f"beam 1            token {beam1['token_exact'] * 100:.4f}%  "
                f"string {beam1['string_exact'] * 100:.4f}%  edit {beam1['mean_edit']:.4f}"
            ),
            (
                f"beam 1 vs generate identical {payload['greedy_agreement']['identical']}"
                f"/{payload['greedy_agreement']['n']}"
            ),
        ]
    )
    if payload["greedy_agreement"]["mismatches"]:
        lines.append("beam 1 mismatches, inspect the implementation before reading the wider beams")
        for item in payload["greedy_agreement"]["mismatches"][:5]:
            lines.append(f"  greedy {item['greedy']}")
            lines.append(f"  beam1  {item['beam']}")
    lines.extend(["", "Scores"])
    lines.append(
        f"{'config':<16} {'raw pred':>10} {'raw ref':>10} {'pen pred':>10} {'pen ref':>10} {'ref ranks higher':>18}"
    )
    for name, _width, _alpha in CONFIGS:
        overall = payload["configs"][name]["overall"]
        lines.append(
            f"{name:<16} {overall['mean_raw_logprob_prediction']:>10.3f} "
            f"{overall['mean_raw_logprob_reference']:>10.3f} "
            f"{overall['mean_penalized_logprob_prediction']:>10.3f} "
            f"{overall['mean_penalized_logprob_reference']:>10.3f} "
            f"{overall['reference_outranks_prediction'] * 100:>17.2f}%"
        )
    lines.extend(["", "Token exact by reference content length"])
    header = f"{'bin':<8}" + "".join(f"{name:>16}" for name, _w, _a in CONFIGS)
    lines.append(header)
    for bin_name in LENGTH_BINS:
        cells = []
        for name, _width, _alpha in CONFIGS:
            bucket = payload["configs"][name]["by_reference_length"][bin_name]
            cells.append(f"{bucket['token_exact'] * 100:>15.2f}%")
        count = payload["configs"]["beam1"]["by_reference_length"][bin_name]["n"]
        lines.append(f"{bin_name:<8}" + "".join(cells) + f"   n={count}")
    lines.extend(["", "Mean predicted content tokens by reference length"])
    lines.append(header)
    for bin_name in LENGTH_BINS:
        cells = []
        for name, _width, _alpha in CONFIGS:
            bucket = payload["configs"][name]["by_reference_length"][bin_name]
            cells.append(f"{bucket['mean_predicted_content_tokens']:>16.2f}")
        lines.append(f"{bin_name:<8}" + "".join(cells))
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
    tallies = {name: Tally() for name, _width, _alpha in CONFIGS}
    identical = 0
    compared = 0
    mismatches: list[dict[str, str]] = []
    eos_id = vocab.eos
    bos_id = vocab.bos
    max_tokens = int(config["max_tokens"])
    seen = 0
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            batch_images = batch["images"].to(device, non_blocking=True)
            batch_widths = batch["widths"].to(device, non_blocking=True)
            tgt_in = batch["tgt_in"].to(device, non_blocking=True)
            tgt_out = batch["tgt_out"].to(device, non_blocking=True)
            tgt_pad = batch["tgt_pad"].to(device, non_blocking=True)
            memory, memory_pad = model.encode(batch_images, batch_widths)
            reference_scores = reference_logprob(model, memory, memory_pad, tgt_in, tgt_out, tgt_pad, vocab.pad)
            reference_lengths = tgt_out.ne(vocab.pad).sum(dim=-1).tolist()
            greedy_rows = model.generate(batch_images, batch_widths, bos_id, eos_id, max_tokens).tolist()
            decoded = {
                name: beam_search(model, memory, memory_pad, bos_id, eos_id, max_tokens, width, alpha)
                for name, width, alpha in CONFIGS
            }
            for row, formula in enumerate(batch["formulas"]):
                formula = str(formula)
                greedy_ids = trim_at_eos(greedy_rows[row], eos_id)
                greedy_text = vocab.detokenize(greedy_ids)
                beam1_ids, _beam1_score = decoded["beam1"]
                beam1_text = vocab.detokenize(beam1_ids[row])
                compared += 1
                if beam1_ids[row] == greedy_ids:
                    identical += 1
                elif len(mismatches) < 5:
                    mismatches.append({"greedy": greedy_text, "beam": beam1_text})
                reference_content = content_length(formula)
                raw_reference = float(reference_scores[row])
                reference_length = int(reference_lengths[row])
                for name, _width, alpha in CONFIGS:
                    sequences, raw_scores = decoded[name]
                    prediction_ids = sequences[row]
                    prediction = vocab.detokenize(prediction_ids)
                    raw_prediction = float(raw_scores[row])
                    tallies[name].add(
                        score_pair(formula, prediction),
                        reference_content,
                        content_length(prediction),
                        eos_id in prediction_ids,
                        raw_prediction,
                        raw_reference,
                        penalized_score(raw_prediction, len(prediction_ids), alpha),
                        penalized_score(raw_reference, reference_length, alpha),
                    )
            seen += len(batch["formulas"])
            if batch_index % 10 == 0 or batch_index == len(loader):
                print(f"beam search {seen}/{len(loader.dataset)}", flush=True)
    payload = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "step": int(checkpoint.get("step", -1)),
        "canvas": f"{int(config['height'])}x{int(config['max_width'])}",
        "max_tokens": max_tokens,
        "n": seen,
        "length_penalty": "log P / ((5 + length) / 6) ** alpha",
        "published_greedy": {
            "token_exact": GREEDY_TOKEN_EXACT,
            "string_exact": GREEDY_STRING_EXACT,
            "mean_edit": GREEDY_MEAN_EDIT,
        },
        "greedy_agreement": {"identical": identical, "n": compared, "mismatches": mismatches},
        "configs": {
            name: {
                "beam_size": width,
                "length_alpha": alpha,
                **tallies[name].to_dict(),
            }
            for name, width, alpha in CONFIGS
        },
    }
    return payload


def self_check() -> None:
    from im2latex_baseline.model import Im2LatexModel

    assert gnmt_ones()
    torch.manual_seed(0)
    model = Im2LatexModel(
        vocab_size=30,
        d_model=32,
        nhead=4,
        num_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        encoder="hybrid",
        encoder_layers=1,
    )
    model.eval()
    images = torch.rand(3, 1, 16, 32)
    widths = torch.tensor([32, 20, 12])
    bos_id, eos_id, max_tokens = 1, 2, 6
    with torch.inference_mode():
        greedy = model.generate(images, widths, bos_id, eos_id, max_tokens)
        memory, memory_pad = model.encode(images, widths)
        beam1, scores1 = beam_search(model, memory, memory_pad, bos_id, eos_id, max_tokens, 1, 0.0)
        beam1_pen, _scores_pen = beam_search(model, memory, memory_pad, bos_id, eos_id, max_tokens, 1, 0.6)
        beam5, scores5 = beam_search(model, memory, memory_pad, bos_id, eos_id, max_tokens, 5, 0.0)
        candidates = beam_candidates(model, memory, memory_pad, bos_id, eos_id, max_tokens, 5, 0.0)
        assert [row[0][0] for row in candidates] == beam5
        assert all(len(row) == 5 for row in candidates)
        for row in range(images.size(0)):
            assert beam1[row] == trim_at_eos(greedy[row].tolist(), eos_id)
            assert beam1_pen[row] == beam1[row]
            assert beam1[row], "beam 1 produced an empty hypothesis"
            tgt = torch.tensor([[bos_id, *beam1[row][:-1]]], dtype=torch.long)
            out = torch.tensor([beam1[row]], dtype=torch.long)
            pad = torch.zeros_like(tgt, dtype=torch.bool)
            logits = model.decode(memory[row : row + 1], tgt, memory_pad[row : row + 1], pad)
            token_log = F.log_softmax(logits, dim=-1).gather(-1, out.unsqueeze(-1)).sum()
            assert abs(float(token_log) - scores1[row]) < 1e-3
            assert scores5[row] <= 0.0
    print("self-check ok")


def gnmt_ones() -> bool:
    from im2latex_baseline.beam_search import gnmt_penalty

    lengths = torch.tensor([1, 7])
    assert torch.allclose(gnmt_penalty(lengths, 0.0), torch.ones(2))
    assert abs(float(gnmt_penalty(lengths, 1.0)[0]) - 1.0) < 1e-6
    assert abs(float(gnmt_penalty(lengths, 1.0)[1]) - 2.0) < 1e-6
    assert abs(penalized_score(-12.0, 7, 0.0) - -12.0) < 1e-6
    assert abs(penalized_score(-12.0, 7, 1.0) - -6.0) < 1e-6
    return True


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
