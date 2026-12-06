"""First-error analysis for a finished image-to-LaTeX checkpoint.

Teacher forcing shows the decoder the correct history and scores the next
token. The first mismatch is the earliest point at which the formula is
already wrong. Greedy decoding then continues from the model's own tokens, so
the tokens after that point show how fast an error spreads.

This does not train. Run it on Hybrid D 50k and Hybrid C 46k and compare the
category error rates, the rank of the correct token, and the paired accuracy
after the first break.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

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
from im2latex_baseline.diagnose_decode import content_length, is_layout, make_loader
from im2latex_baseline.metrics import score_pair
from im2latex_baseline.vocab import Vocab

# Order is the report order. Space is an ordinary whitespace run. Spacing
# commands still count as content tokens, matching decode_diagnosis.json.
CATEGORIES = (
    "symbol",
    "command",
    "structure",
    "layout",
    "spacing_command",
    "space",
    "eos",
    "other",
)
STRUCTURE = frozenset({"{", "}", "^", "_"})
LAYOUT = frozenset({"&", "\\\\", r"\begin", r"\end"})
SPACING_COMMANDS = frozenset(
    {
        r"\,",
        r"\;",
        r"\:",
        r"\!",
        r"\ ",
        "~",
        r"\quad",
        r"\qquad",
        r"\enspace",
        r"\hspace",
        r"\thinspace",
        r"\medspace",
        r"\thickspace",
        r"\negthinspace",
        r"\negmedspace",
        r"\negthickspace",
    }
)
ABS_BINS = ("0-4", "5-9", "10-19", "20-39", "40+")
REL_BINS = ("0-20%", "20-40%", "40-60%", "60-80%", "80-100%")
RANK_BINS = ("1", "2", "3", "4-5", "6-10", "11+")
DEFINITIONS = (
    "Content tokens are every target except whitespace runs. They include EOS, LaTeX commands, and spacing commands such as \\, and \\quad.",
    "Teacher-forced content accuracy is correct content tokens divided by content tokens. It is the same quantity as teacher_forced_content_token_accuracy in decode_diagnosis.json.",
    "Content-sequence exact means every content token, including EOS, is correct when the decoder is shown the true history. Ordinary spaces may still be wrong.",
    "Body-sequence exact is the same rule with EOS removed. It is the sequence score that lines up with greedy token exact.",
    "Greedy token exact uses the training tokenizer with whitespace removed, the same rule as evaluate.py. EOS ends the prediction and is not itself a scored token.",
    "Exposure only means the body sequence is exact under teacher forcing, but greedy token exact is false. The symbols were locally solvable, and decoding from the model's own tokens changed them.",
    "The first break is the earliest target whose argmax is wrong, including spaces. Greedy history matches teacher forcing up to and including that position.",
    "The first content error ignores ordinary spaces. Its rank is the correct token's rank under the true history. Rank 2 means the correct token was the runner-up.",
    "Top-3 at the first content error means a beam of width 3 still contained the correct token at that step. It does not by itself predict the token-exact rate under beam search.",
    "After the first break, teacher-forced accuracy still uses the true history. Paired greedy accuracy uses only positions the greedy decoder actually produced after that break.",
    "Early EOS in decode_diagnosis.json means greedy emitted EOS and the prediction has fewer content tokens than the reference. Severe early EOS means the prediction is at most half as long. This script does not replace those rates.",
    "Position bins use the decoder index of non-space, non-EOS tokens. A high first-error share for a common symbol is not the same as a high error rate.",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="First-error analysis for one checkpoint")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-root", type=Path, default=default_data_root())
    parser.add_argument("--split", choices=("validate", "test", "train"), default="validate")
    parser.add_argument("--limit", type=int, default=0, help="First N formulas. 0 uses the whole split.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=441)
    parser.add_argument("--output", type=Path, default=Path("first_error.json"))
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("LEFT", "RIGHT"))
    parser.add_argument("--confusions", type=Path, help="Read a first_error.json and list structure and command substitutions.")
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args()


def token_category(token: str) -> str:
    """Bucket one vocabulary token.

    Layout is &, \\\\, \\begin, and \\end. Structure is the four tokens that
    build scripts and groups. A backslash token that is neither of those is a
    command, including \\alpha and \\frac. A whitespace run is space; \\, and
    \\quad are spacing commands.
    """
    if token == "<eos>":
        return "eos"
    if token.strip() == "":
        return "space"
    if token in SPACING_COMMANDS:
        return "spacing_command"
    if token in STRUCTURE:
        return "structure"
    if token in LAYOUT:
        return "layout"
    if token.startswith("\\") and len(token) > 1:
        return "command"
    if len(token) == 1:
        return "symbol"
    return "other"


def symbol_kind(token: str) -> str:
    if token.isalpha():
        return "letter"
    if token.isdigit():
        return "digit"
    return "other_char"


def absolute_bin(index: int) -> str:
    if index < 5:
        return "0-4"
    if index < 10:
        return "5-9"
    if index < 20:
        return "10-19"
    if index < 40:
        return "20-39"
    return "40+"


def relative_bin(index: int, length: int) -> str:
    if length <= 0:
        return REL_BINS[0]
    bucket = min(4, (index * 5) // length)
    return REL_BINS[bucket]


def rank_bin(rank: int) -> str:
    if rank <= 1:
        return "1"
    if rank == 2:
        return "2"
    if rank == 3:
        return "3"
    if rank <= 5:
        return "4-5"
    if rank <= 10:
        return "6-10"
    return "11+"


def rate(numer: float, denom: float) -> float:
    if not denom:
        return 0.0
    return numer / denom


def median(values: list[int]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def trim_generation(ids: list[int], eos_id: int) -> tuple[list[int], bool]:
    """Drop the EOS padding generate() appends after the first EOS."""
    if eos_id in ids:
        return ids[: ids.index(eos_id) + 1], False
    return list(ids), True


def histories_agree(positions: list[dict], greedy_match: list[bool]) -> bool:
    """Greedy argmax must match teacher forcing until the histories diverge."""
    first = next((i for i, item in enumerate(positions) if not item["correct"]), None)
    if first is None:
        return len(greedy_match) == len(positions) and all(greedy_match)
    if first >= len(greedy_match):
        return False
    return all(greedy_match[i] == positions[i]["correct"] for i in range(first + 1))


def positions_from_row(
    ref_ids: list[int],
    pred_ids: list[int],
    ranks: list[int],
    gold_probs: list[float],
    pred_probs: list[float],
    itos: list[str],
) -> list[dict]:
    rows = []
    for index, ref in enumerate(ref_ids):
        gold = itos[ref] if 0 <= ref < len(itos) else "<unk>"
        pred_id = pred_ids[index]
        pred = itos[pred_id] if 0 <= pred_id < len(itos) else "<unk>"
        category = token_category(gold)
        rows.append(
            {
                "index": index,
                "category": category,
                "correct": pred_id == ref,
                "gold": gold,
                "pred": pred,
                "rank": int(ranks[index]),
                "gold_prob": float(gold_probs[index]),
                "pred_prob": float(pred_probs[index]),
                "symbol_kind": symbol_kind(gold) if category == "symbol" else "",
            }
        )
    return rows


def greedy_from_memory(model, memory, memory_pad, bos_id: int, eos_id: int, max_tokens: int) -> torch.Tensor:
    """Same loop as Im2LatexModel.generate, reusing an existing encoder state."""
    batch_size = memory.size(0)
    tokens = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=memory.device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=memory.device)
    for _ in range(max_tokens + 1):
        logits = model.decode(memory, tokens, memory_pad)
        nxt = logits[:, -1].argmax(dim=-1)
        nxt = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
        finished = finished | nxt.eq(eos_id)
        tokens = torch.cat([tokens, nxt[:, None]], dim=1)
        if bool(finished.all()):
            break
    return tokens[:, 1:]


class Accumulator:
    """Running totals for one population of formulas."""

    def __init__(self) -> None:
        self.n = 0
        self.token_n = 0
        self.correct = 0
        self.content_n = 0
        self.content_correct = 0
        self.body_n = 0
        self.body_correct = 0
        self.sequence_exact = 0
        self.body_sequence_exact = 0
        self.greedy_exact = 0
        self.exposure_only = 0
        self.eos_only = 0
        self.spacing_only = 0
        self.spacing_only_greedy_exact = 0
        self.space_run_only = 0
        self.disagreement = 0
        self.truncated = 0
        self.ref_content_len = 0
        self.pred_content_len = 0
        self.category_tokens: Counter[str] = Counter()
        self.category_errors: Counter[str] = Counter()
        self.symbol_tokens: Counter[str] = Counter()
        self.symbol_errors: Counter[str] = Counter()
        self.first_break: Counter[str] = Counter()
        self.first_break_n = 0
        self.first_break_index_sum = 0
        self.first_break_rel_sum = 0.0
        self.content_error_n = 0
        self.content_error_is_first_break = 0
        self.content_ranks: list[int] = []
        self.content_by_category: Counter[str] = Counter()
        self.content_rank_sum: Counter[str] = Counter()
        self.content_top3: Counter[str] = Counter()
        self.content_gold_prob: dict[str, float] = defaultdict(float)
        self.content_pred_prob: dict[str, float] = defaultdict(float)
        self.content_index_sum = 0
        self.content_rel_sum = 0.0
        self.rank_bins: Counter[str] = Counter()
        self.first_pos_bins: Counter[str] = Counter()
        self.abs_tokens: Counter[str] = Counter()
        self.abs_correct: Counter[str] = Counter()
        self.rel_tokens: Counter[str] = Counter()
        self.rel_correct: Counter[str] = Counter()
        self.after_tf_correct = 0
        self.after_tf_n = 0
        self.after_tf_next_correct = 0
        self.after_tf_next_n = 0
        self.after_tf_next5_correct = 0
        self.after_tf_next5_n = 0
        self.break_with_follow = 0
        self.greedy_stopped = 0
        self.paired_n = 0
        self.paired_rest_n = 0
        self.paired_tf_rest = 0
        self.paired_g_rest = 0
        self.paired_tf_next = 0
        self.paired_g_next = 0
        self.paired_next5_n = 0
        self.paired_tf_next5 = 0
        self.paired_g_next5 = 0
        self.token_count: Counter[str] = Counter()
        self.token_errors: Counter[str] = Counter()
        self.token_preds: dict[str, Counter[str]] = defaultdict(Counter)
        self.first_confusions: Counter[tuple[str, str]] = Counter()
        self.examples: dict[str, list[dict]] = defaultdict(list)

    def add(
        self,
        formula: str,
        layout: bool,
        positions: list[dict],
        greedy_match: list[bool],
        greedy_exact: bool,
        truncated: bool,
        reference_content_len: int,
        predicted_content_len: int,
    ) -> None:
        self.n += 1
        self.truncated += int(truncated)
        self.ref_content_len += reference_content_len
        self.pred_content_len += predicted_content_len
        self.greedy_exact += int(greedy_exact)
        if not histories_agree(positions, greedy_match):
            self.disagreement += 1
        wrong = []
        for item in positions:
            self.token_n += 1
            self.correct += int(item["correct"])
            self.category_tokens[item["category"]] += 1
            if not item["correct"]:
                self.category_errors[item["category"]] += 1
                wrong.append(item)
            if item["category"] != "space":
                self.content_n += 1
                self.content_correct += int(item["correct"])
                self.token_count[item["gold"]] += 1
                if not item["correct"]:
                    self.token_errors[item["gold"]] += 1
                    self.token_preds[item["gold"]][item["pred"]] += 1
            if item["category"] not in ("space", "eos"):
                self.body_n += 1
                self.body_correct += int(item["correct"])
                bucket = absolute_bin(item["index"])
                self.abs_tokens[bucket] += 1
                self.abs_correct[bucket] += int(item["correct"])
                rel = relative_bin(item["index"], len(positions))
                self.rel_tokens[rel] += 1
                self.rel_correct[rel] += int(item["correct"])
            if item["category"] == "symbol":
                self.symbol_tokens[item["symbol_kind"]] += 1
                self.symbol_errors[item["symbol_kind"]] += int(not item["correct"])
        content_exact = all(item["correct"] for item in positions if item["category"] != "space")
        body_exact = all(item["correct"] for item in positions if item["category"] not in ("space", "eos"))
        content_wrong = [item for item in wrong if item["category"] != "space"]
        self.sequence_exact += int(content_exact)
        self.body_sequence_exact += int(body_exact)
        if body_exact and not greedy_exact:
            self.exposure_only += 1
        if content_wrong and all(item["category"] == "eos" for item in content_wrong):
            self.eos_only += 1
        if wrong and all(item["category"] in ("space", "spacing_command") for item in wrong):
            self.spacing_only += 1
            self.spacing_only_greedy_exact += int(greedy_exact)
        if wrong and all(item["category"] == "space" for item in wrong):
            self.space_run_only += 1

        first_i = next((i for i, item in enumerate(positions) if not item["correct"]), None)
        if first_i is None:
            self.first_break["perfect"] += 1
        else:
            first = positions[first_i]
            self.first_break[first["category"]] += 1
            self.first_break_n += 1
            self.first_break_index_sum += first_i
            self.first_break_rel_sum += first_i / max(len(positions), 1)
            follow = positions[first_i + 1 :]
            if follow:
                self.break_with_follow += 1
                flags = [item["correct"] for item in follow]
                self.after_tf_n += len(flags)
                self.after_tf_correct += sum(flags)
                self.after_tf_next_n += 1
                self.after_tf_next_correct += int(flags[0])
                head = flags[:5]
                self.after_tf_next5_n += len(head)
                self.after_tf_next5_correct += sum(head)
                g_follow = greedy_match[first_i + 1 :]
                if not g_follow:
                    self.greedy_stopped += 1
                else:
                    overlap = min(len(follow), len(g_follow))
                    self.paired_n += 1
                    self.paired_rest_n += overlap
                    self.paired_tf_rest += sum(item["correct"] for item in follow[:overlap])
                    self.paired_g_rest += sum(g_follow[:overlap])
                    self.paired_tf_next += int(follow[0]["correct"])
                    self.paired_g_next += int(g_follow[0])
                    head_n = min(5, overlap)
                    self.paired_next5_n += head_n
                    self.paired_tf_next5 += sum(item["correct"] for item in follow[:head_n])
                    self.paired_g_next5 += sum(g_follow[:head_n])

        content_i = next(
            (i for i, item in enumerate(positions) if item["category"] != "space" and not item["correct"]),
            None,
        )
        if content_i is None:
            return
        found = positions[content_i]
        self.content_error_n += 1
        self.content_ranks.append(found["rank"])
        self.content_index_sum += content_i
        self.content_rel_sum += content_i / max(len(positions), 1)
        self.content_error_is_first_break += int(content_i == first_i)
        category = found["category"]
        self.content_by_category[category] += 1
        self.content_rank_sum[category] += found["rank"]
        self.content_top3[category] += int(found["rank"] <= 3)
        self.content_gold_prob[category] += found["gold_prob"]
        self.content_pred_prob[category] += found["pred_prob"]
        self.rank_bins[rank_bin(found["rank"])] += 1
        self.first_pos_bins[absolute_bin(content_i)] += 1
        self.first_confusions[(found["gold"], found["pred"])] += 1
        self._keep_example(
            {
                "formula": formula,
                "layout": layout,
                "index": content_i,
                "category": category,
                "gold": found["gold"],
                "pred": found["pred"],
                "rank": found["rank"],
                "gold_prob": round(found["gold_prob"], 4),
                "pred_prob": round(found["pred_prob"], 4),
            }
        )

    def _keep_example(self, item: dict) -> None:
        bucket = self.examples[item["category"]]
        bucket.append(item)
        bucket.sort(key=lambda row: (-row["pred_prob"], row["index"], row["gold"]))
        del bucket[4:]

    def _count_row(self, name: str, tokens: int, errors: int, content_errors: int, all_errors: int) -> dict:
        return {
            "tokens": tokens,
            "errors": errors,
            "error_rate": rate(errors, tokens),
            "share_of_content_errors": 0.0 if name == "space" else rate(errors, content_errors),
            "share_of_all_errors": rate(errors, all_errors),
        }

    def to_dict(self, min_support: int = 10) -> dict:
        content_errors = sum(self.category_errors[name] for name in CATEGORIES if name != "space")
        all_errors = sum(self.category_errors.values())
        categories = {
            name: self._count_row(
                name,
                self.category_tokens[name],
                self.category_errors[name],
                content_errors,
                all_errors,
            )
            for name in CATEGORIES
        }
        symbol_kinds = {
            name: self._count_row(
                name,
                self.symbol_tokens[name],
                self.symbol_errors[name],
                content_errors,
                all_errors,
            )
            for name in ("letter", "digit", "other_char")
        }
        by_category = {}
        for name in CATEGORIES:
            count = self.content_by_category[name]
            by_category[name] = {
                "count": count,
                "share": rate(count, self.content_error_n),
                "mean_rank": rate(self.content_rank_sum[name], count),
                "top3_rate": rate(self.content_top3[name], count),
                "mean_gold_prob": rate(self.content_gold_prob[name], count),
                "mean_pred_prob": rate(self.content_pred_prob[name], count),
            }
        top_tokens = []
        for token, count in self.token_count.items():
            errors = self.token_errors[token]
            if count < min_support or errors <= 0:
                continue
            prediction, predicted_n = self.token_preds[token].most_common(1)[0]
            top_tokens.append(
                {
                    "token": token,
                    "tokens": count,
                    "errors": errors,
                    "error_rate": rate(errors, count),
                    "top_prediction": prediction,
                    "top_prediction_count": predicted_n,
                }
            )
        top_tokens.sort(key=lambda item: (-item["errors"], -item["error_rate"], item["token"]))
        confusions = [
            {"gold": gold, "pred": pred, "count": count, "category": token_category(gold)}
            for (gold, pred), count in self.first_confusions.most_common(20)
        ]
        confusion_by_category = {}
        grouped: dict[str, list[tuple[tuple[str, str], int]]] = {name: [] for name in CATEGORIES}
        for pair, count in self.first_confusions.items():
            grouped[token_category(pair[0])].append((pair, count))
        for name in ("structure", "command"):
            grouped[name].sort(key=lambda item: (-item[1], item[0][0], item[0][1]))
            confusion_by_category[name] = [
                {"gold": gold, "pred": pred, "count": count}
                for (gold, pred), count in grouped[name][:15]
            ]
        examples = []
        for name in CATEGORIES:
            examples.extend(self.examples.get(name, []))
        return {
            "n": self.n,
            "tokens": self.token_n,
            "content_tokens": self.content_n,
            "teacher_forced_token_accuracy": rate(self.correct, self.token_n),
            "teacher_forced_content_accuracy": rate(self.content_correct, self.content_n),
            "teacher_forced_body_accuracy": rate(self.body_correct, self.body_n),
            "teacher_forced_content_sequence_exact": rate(self.sequence_exact, self.n),
            "teacher_forced_body_sequence_exact": rate(self.body_sequence_exact, self.n),
            "greedy_token_exact": rate(self.greedy_exact, self.n),
            "exposure_only": rate(self.exposure_only, self.n),
            "local_body_failure": rate(self.n - self.body_sequence_exact, self.n),
            "local_content_failure": rate(self.n - self.sequence_exact, self.n),
            "eos_only_formulas": self.eos_only,
            "spacing_only_formulas": self.spacing_only,
            "spacing_only_greedy_exact": self.spacing_only_greedy_exact,
            "space_run_only_formulas": self.space_run_only,
            "teacher_greedy_prefix_agreement": rate(self.n - self.disagreement, self.n),
            "truncation_rate": rate(self.truncated, self.n),
            "mean_reference_content_tokens": rate(self.ref_content_len, self.n),
            "mean_predicted_content_tokens": rate(self.pred_content_len, self.n),
            "categories": categories,
            "symbol_kinds": symbol_kinds,
            "first_break": {
                "perfect": self.first_break["perfect"],
                "by_category": {name: self.first_break[name] for name in CATEGORIES},
                "mean_index": rate(self.first_break_index_sum, self.first_break_n),
                "mean_relative_index": rate(self.first_break_rel_sum, self.first_break_n),
            },
            "first_content_error": {
                "n": self.content_error_n,
                "also_first_break": self.content_error_is_first_break,
                "by_category": by_category,
                "rank": {name: self.rank_bins[name] for name in RANK_BINS},
                "top3_rate": rate(sum(self.content_top3.values()), self.content_error_n),
                "mean_rank": rate(sum(self.content_ranks), self.content_error_n),
                "median_rank": median(self.content_ranks),
                "mean_gold_prob": rate(sum(self.content_gold_prob.values()), self.content_error_n),
                "mean_pred_prob": rate(sum(self.content_pred_prob.values()), self.content_error_n),
                "mean_index": rate(self.content_index_sum, self.content_error_n),
                "mean_relative_index": rate(self.content_rel_sum, self.content_error_n),
                "position_bins": {name: self.first_pos_bins[name] for name in ABS_BINS},
            },
            "after_first_break": {
                "formulas_with_a_later_token": self.break_with_follow,
                "teacher_forced_remaining_accuracy": rate(self.after_tf_correct, self.after_tf_n),
                "teacher_forced_remaining_tokens": self.after_tf_n,
                "teacher_forced_next_accuracy": rate(self.after_tf_next_correct, self.after_tf_next_n),
                "teacher_forced_next5_accuracy": rate(self.after_tf_next5_correct, self.after_tf_next5_n),
                "greedy_stopped": self.greedy_stopped,
                "paired_formulas": self.paired_n,
                "paired_tokens": self.paired_rest_n,
                "paired_teacher_forced_accuracy": rate(self.paired_tf_rest, self.paired_rest_n),
                "paired_greedy_accuracy": rate(self.paired_g_rest, self.paired_rest_n),
                "paired_teacher_forced_next_accuracy": rate(self.paired_tf_next, self.paired_n),
                "paired_greedy_next_accuracy": rate(self.paired_g_next, self.paired_n),
                "paired_next5_tokens": self.paired_next5_n,
                "paired_teacher_forced_next5_accuracy": rate(self.paired_tf_next5, self.paired_next5_n),
                "paired_greedy_next5_accuracy": rate(self.paired_g_next5, self.paired_next5_n),
            },
            "position_accuracy": {
                name: {
                    "tokens": self.abs_tokens[name],
                    "accuracy": rate(self.abs_correct[name], self.abs_tokens[name]),
                }
                for name in ABS_BINS
            },
            "relative_accuracy": {
                name: {
                    "tokens": self.rel_tokens[name],
                    "accuracy": rate(self.rel_correct[name], self.rel_tokens[name]),
                }
                for name in REL_BINS
            },
            "top_tokens": top_tokens[:25],
            "first_error_confusions": confusions,
            "first_error_confusions_by_category": confusion_by_category,
            "examples": examples,
        }


def _percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def _category_lines(summary: dict) -> list[str]:
    lines = ["category           tokens   errors  error_rate  share_of_content_errors"]
    for name in CATEGORIES:
        row = summary["categories"][name]
        lines.append(
            f"{name:<16} {row['tokens']:>8} {row['errors']:>8} "
            f"{_percent(row['error_rate']):>11} {_percent(row['share_of_content_errors']):>24}"
        )
    return lines


def _reading(summary: dict) -> list[str]:
    content_errors = sum(summary["categories"][name]["errors"] for name in CATEGORIES if name != "space")
    shares = []
    for name in ("symbol", "command", "structure", "layout", "spacing_command", "eos"):
        errors = summary["categories"][name]["errors"]
        shares.append(f"{name} {_percent(rate(errors, content_errors))}")
    first = summary["first_content_error"]
    after = summary["after_first_break"]
    first_shares = []
    for name in ("symbol", "command", "structure", "layout", "spacing_command", "eos"):
        first_shares.append(f"{name} {_percent(first['by_category'][name]['share'])}")
    return [
        (
            f"Of the content-token errors, {', '.join(shares)}."
        ),
        (
            f"Teacher forcing already misses a body token on {_percent(summary['local_body_failure'])} of formulas. "
            f"Greedy token exact is {_percent(summary['greedy_token_exact'])}. "
            f"Exposure only, a perfect body sequence that greedy decoding misses, is {_percent(summary['exposure_only'])}."
        ),
        (
            f"The first content error falls on {', '.join(first_shares)}. "
            f"The correct token is rank 2 for {first['rank']['2']} first content errors and rank 3 for {first['rank']['3']}. "
            f"It is inside the top 3 for {_percent(first['top3_rate'])} of them."
        ),
        (
            f"On the next token after the first break, teacher forcing is "
            f"{_percent(after['paired_teacher_forced_next_accuracy'])} and greedy is "
            f"{_percent(after['paired_greedy_next_accuracy'])} "
            f"across {after['paired_formulas']} formulas that kept generating. "
            f"Greedy stopped at the break in {after['greedy_stopped']} formulas."
        ),
    ]


def format_report(payload: dict) -> str:
    summary = payload["overall"]
    first = summary["first_content_error"]
    after = summary["after_first_break"]
    lines = [
        f"checkpoint {payload['checkpoint']}",
        f"split {payload['split']} n={summary['n']} step {payload.get('step', '')}",
        "",
        "Definitions",
    ]
    lines.extend(f"- {item}" for item in payload["definitions"])
    lines.extend(
        [
            "",
            "Headline",
            f"teacher-forced content accuracy {summary['teacher_forced_content_accuracy']:.4f}",
            f"teacher-forced body accuracy {summary['teacher_forced_body_accuracy']:.4f}  (excludes spaces and EOS)",
            f"content-sequence exact {summary['teacher_forced_content_sequence_exact']:.4f}  (includes EOS)",
            f"body-sequence exact {summary['teacher_forced_body_sequence_exact']:.4f}",
            f"greedy token exact {summary['greedy_token_exact']:.4f}",
            f"exposure only {summary['exposure_only']:.4f}",
            f"local body failure {summary['local_body_failure']:.4f}",
            f"eos-only formulas {summary['eos_only_formulas']}",
            (
                f"mean content tokens reference {summary['mean_reference_content_tokens']:.2f} "
                f"predicted {summary['mean_predicted_content_tokens']:.2f}"
            ),
            (
                f"teacher/greedy prefix agreement {summary['teacher_greedy_prefix_agreement']:.4f} "
                f"truncation {summary['truncation_rate']:.4f}"
            ),
            (
                f"space-run-only formulas {summary['space_run_only_formulas']}  "
                f"spacing-only formulas {summary['spacing_only_formulas']} "
                f"of which greedy still exact {summary['spacing_only_greedy_exact']}"
            ),
            "",
            "Where the content-token errors are",
        ]
    )
    lines.extend(_category_lines(summary))
    lines.extend(["", "Symbol kinds  (letters, digits, and other single characters)"])
    for name, row in summary["symbol_kinds"].items():
        lines.append(
            f"{name:<16} {row['tokens']:>8} {row['errors']:>8} "
            f"{_percent(row['error_rate']):>11} {_percent(row['share_of_content_errors']):>11}"
        )
    lines.extend(
        [
            "",
            "First content error",
            (
                f"n={first['n']}  also the first break {first['also_first_break']}  "
                f"mean index {first['mean_index']:.2f}  relative {first['mean_relative_index']:.3f}"
            ),
            (
                f"mean rank {first['mean_rank']:.2f}  median {first['median_rank']:.1f}  "
                f"top3 {_percent(first['top3_rate'])}  "
                f"mean gold prob {first['mean_gold_prob']:.3f}  mean pred prob {first['mean_pred_prob']:.3f}"
            ),
            "rank " + "  ".join(f"{name}={first['rank'][name]}" for name in RANK_BINS),
            "position " + "  ".join(f"{name}={first['position_bins'][name]}" for name in ABS_BINS),
        ]
    )
    for name in CATEGORIES:
        row = first["by_category"][name]
        if row["count"] == 0:
            continue
        lines.append(
            f"  {name:<16} n={row['count']:<6} share={_percent(row['share']):>8} "
            f"mean_rank={row['mean_rank']:.2f} top3={_percent(row['top3_rate'])} "
            f"gold_p={row['mean_gold_prob']:.3f} pred_p={row['mean_pred_prob']:.3f}"
        )
    broke = summary["first_break"]
    lines.extend(["", "First break, including spaces", f"perfect {broke['perfect']}"])
    for name in CATEGORIES:
        count = broke["by_category"][name]
        if count:
            lines.append(f"  {name:<16} {count}")
    lines.extend(
        [
            "",
            "After the first break",
            (
                f"later token still in the reference: {after['formulas_with_a_later_token']}  "
                f"teacher-forced remaining {after['teacher_forced_remaining_accuracy']:.4f} "
                f"next {after['teacher_forced_next_accuracy']:.4f} "
                f"next5 {after['teacher_forced_next5_accuracy']:.4f}"
            ),
            (
                f"paired formulas {after['paired_formulas']}  tokens {after['paired_tokens']}  "
                f"teacher {after['paired_teacher_forced_accuracy']:.4f}  "
                f"greedy {after['paired_greedy_accuracy']:.4f}"
            ),
            (
                f"paired next teacher {after['paired_teacher_forced_next_accuracy']:.4f}  "
                f"greedy {after['paired_greedy_next_accuracy']:.4f}  "
                f"next5 teacher {after['paired_teacher_forced_next5_accuracy']:.4f}  "
                f"greedy {after['paired_greedy_next5_accuracy']:.4f}"
            ),
            f"greedy stopped at the break {after['greedy_stopped']}",
            "",
            "Body-token accuracy by decoder index  (no spaces, no EOS)",
        ]
    )
    for name in ABS_BINS:
        row = summary["position_accuracy"][name]
        lines.append(f"{name:<8} n={row['tokens']:<8} accuracy={row['accuracy']:.4f}")
    lines.append("")
    lines.append("Body-token accuracy by relative decoder index")
    for name in REL_BINS:
        row = summary["relative_accuracy"][name]
        lines.append(f"{name:<8} n={row['tokens']:<8} accuracy={row['accuracy']:.4f}")
    lines.extend(["", "Layout against other formulas"])
    for name in ("layout", "other"):
        group = payload["by_group"][name]
        layout_rate = group["categories"]["layout"]["error_rate"]
        structure_rate = group["categories"]["structure"]["error_rate"]
        lines.append(
            f"{name:<8} n={group['n']:<6} content {group['teacher_forced_content_accuracy']:.4f} "
            f"body_seq {group['teacher_forced_body_sequence_exact']:.4f} "
            f"greedy {group['greedy_token_exact']:.4f} "
            f"structure_err {structure_rate:.4f} layout_err {layout_rate:.4f}"
        )
    lines.extend(["", "Tokens with the most content errors  (at least 10 occurrences)"])
    for item in summary["top_tokens"]:
        lines.append(
            f"{item['token']!r:<18} n={item['tokens']:<6} errors={item['errors']:<5} "
            f"rate={item['error_rate']:.3f} -> {item['top_prediction']!r} x{item['top_prediction_count']}"
        )
    lines.extend(["", "Most common substitutions at the first content error"])
    for item in summary["first_error_confusions"]:
        lines.append(f"{item['gold']!r:<18} -> {item['pred']!r:<18} {item['count']}")
    lines.extend(["", "High-confidence first content errors"])
    shown = 0
    for item in summary["examples"]:
        if shown >= 16:
            break
        formula = item["formula"]
        if len(formula) > 140:
            formula = formula[:137] + "..."
        lines.append(
            f"{item['category']:<16} rank={item['rank']:<4} p={item['pred_prob']:.3f} "
            f"gold_p={item['gold_prob']:.3f} {item['gold']!r} -> {item['pred']!r}"
        )
        lines.append(f"  {formula}")
        shown += 1
    lines.extend(["", "Reading"])
    lines.extend(_reading(summary))
    return "\n".join(lines)


def checkpoint_label(payload: dict) -> str:
    path = Path(str(payload.get("checkpoint", "checkpoint")))
    return f"{path.parent.name}/{path.name}"


def format_comparison(left: dict, right: dict) -> str:
    left_name = checkpoint_label(left)
    right_name = checkpoint_label(right)
    rows = (
        ("content accuracy", "teacher_forced_content_accuracy"),
        ("body accuracy", "teacher_forced_body_accuracy"),
        ("body sequence exact", "teacher_forced_body_sequence_exact"),
        ("greedy token exact", "greedy_token_exact"),
        ("exposure only", "exposure_only"),
        ("local body failure", "local_body_failure"),
    )
    lines = [f"{'':<22} {left_name:>28} {right_name:>28}"]
    for title, key in rows:
        lines.append(f"{title:<22} {left['overall'][key]:>28.4f} {right['overall'][key]:>28.4f}")
    lines.extend(["", f"{'category error rate':<22} {left_name:>28} {right_name:>28}"])
    for name in CATEGORIES:
        lines.append(
            f"{name:<22} {left['overall']['categories'][name]['error_rate']:>28.4f} "
            f"{right['overall']['categories'][name]['error_rate']:>28.4f}"
        )
    lines.extend(["", f"{'first-error share':<22} {left_name:>28} {right_name:>28}"])
    for name in CATEGORIES:
        lines.append(
            f"{name:<22} {left['overall']['first_content_error']['by_category'][name]['share']:>28.4f} "
            f"{right['overall']['first_content_error']['by_category'][name]['share']:>28.4f}"
        )
    left_after = left["overall"]["after_first_break"]
    right_after = right["overall"]["after_first_break"]
    lines.extend(
        [
            "",
            (
                f"top3 at first content error  {left['overall']['first_content_error']['top3_rate']:.4f}  "
                f"{right['overall']['first_content_error']['top3_rate']:.4f}"
            ),
            (
                f"paired next teacher/greedy  "
                f"{left_after['paired_teacher_forced_next_accuracy']:.4f}/"
                f"{left_after['paired_greedy_next_accuracy']:.4f}  "
                f"{right_after['paired_teacher_forced_next_accuracy']:.4f}/"
                f"{right_after['paired_greedy_next_accuracy']:.4f}"
            ),
        ]
    )
    return "\n".join(lines)


def build_payload(checkpoint: str, split: str, step: int, canvas: str, max_tokens: int, overall: Accumulator, groups: dict[str, Accumulator]) -> dict:
    return {
        "checkpoint": checkpoint,
        "split": split,
        "step": step,
        "canvas": canvas,
        "max_tokens": max_tokens,
        "definitions": list(DEFINITIONS),
        "overall": overall.to_dict(),
        "by_group": {name: groups[name].to_dict() for name in ("layout", "other")},
    }


def run_diagnosis(args: argparse.Namespace) -> dict:
    if args.checkpoint is None or not args.checkpoint.is_file():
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
    overall = Accumulator()
    groups = {"layout": Accumulator(), "other": Accumulator()}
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
            logits = model.decode(memory, tgt_in, memory_pad, tgt_pad)
            generated = greedy_from_memory(model, memory, memory_pad, bos_id, eos_id, max_tokens)
            predicted = logits.argmax(dim=-1)
            gold_logit = logits.gather(-1, tgt_out.unsqueeze(-1)).squeeze(-1)
            ranks = 1 + (logits > gold_logit.unsqueeze(-1)).sum(dim=-1)
            log_prob = F.log_softmax(logits, dim=-1)
            gold_prob = log_prob.gather(-1, tgt_out.unsqueeze(-1)).squeeze(-1).exp()
            pred_prob = log_prob.gather(-1, predicted.unsqueeze(-1)).squeeze(-1).exp()
            lengths = tgt_out.ne(vocab.pad).sum(dim=-1).tolist()
            ref_rows = tgt_out.tolist()
            pred_rows = predicted.tolist()
            rank_rows = ranks.tolist()
            gold_rows = gold_prob.tolist()
            pred_prob_rows = pred_prob.tolist()
            generated_rows = generated.tolist()
            for row, formula in enumerate(batch["formulas"]):
                formula = str(formula)
                length = int(lengths[row])
                positions = positions_from_row(
                    ref_rows[row][:length],
                    pred_rows[row][:length],
                    rank_rows[row][:length],
                    gold_rows[row][:length],
                    pred_prob_rows[row][:length],
                    vocab.itos,
                )
                trimmed, truncated = trim_generation(generated_rows[row], eos_id)
                reference = ref_rows[row][:length]
                greedy_match = [trimmed[index] == reference[index] for index in range(min(len(trimmed), length))]
                prediction = vocab.detokenize(generated_rows[row])
                greedy_exact = bool(score_pair(formula, prediction)["token_exact"])
                layout = is_layout(formula)
                arguments = (
                    formula,
                    layout,
                    positions,
                    greedy_match,
                    greedy_exact,
                    truncated,
                    content_length(formula),
                    content_length(prediction),
                )
                overall.add(*arguments)
                groups["layout" if layout else "other"].add(*arguments)
            seen += len(batch["formulas"])
            if batch_index % 20 == 0 or batch_index == len(loader):
                print(f"first error {seen}/{len(loader.dataset)}", flush=True)
    return build_payload(
        str(args.checkpoint),
        args.split,
        int(checkpoint.get("step", -1)),
        f"{int(config['height'])}x{int(config['max_width'])}",
        max_tokens,
        overall,
        groups,
    )


def self_check() -> None:
    assert token_category("x") == "symbol"
    assert token_category("1") == "symbol"
    assert token_category("+") == "symbol"
    assert token_category(r"\alpha") == "command"
    assert token_category(r"\frac") == "command"
    assert token_category("{") == "structure"
    assert token_category("}") == "structure"
    assert token_category("^") == "structure"
    assert token_category("_") == "structure"
    assert token_category("&") == "layout"
    assert token_category("\\\\") == "layout"
    assert token_category(r"\begin") == "layout"
    assert token_category(r"\end") == "layout"
    assert token_category("<eos>") == "eos"
    assert token_category("  ") == "space"
    assert token_category(r"\,") == "spacing_command"
    assert token_category(r"\quad") == "spacing_command"
    assert token_category(r"\ ") == "spacing_command"
    assert token_category("~") == "spacing_command"
    assert symbol_kind("x") == "letter"
    assert symbol_kind("1") == "digit"
    assert symbol_kind("+") == "other_char"
    assert trim_generation([4, 5, 2, 2, 2], 2) == ([4, 5, 2], False)
    assert trim_generation([4, 5], 2) == ([4, 5], True)

    itos = ["<pad>", "<bos>", "<eos>", "<unk>", "x", "^", "2", "_", "9", " "]
    vocab = Vocab.from_list(itos)
    assert score_pair("x^2", vocab.detokenize([4, 5, 6, 2]))["token_exact"]
    assert not score_pair("x^2", vocab.detokenize([4, 7, 6, 2]))["token_exact"]

    def row(ref: list[int], pred: list[int], ranks: list[int], gold: list[float], chosen: list[float]) -> list[dict]:
        return positions_from_row(ref, pred, ranks, gold, chosen, itos)

    perfect_ids = [4, 5, 6, 2]
    perfect = row(perfect_ids, perfect_ids, [1, 1, 1, 1], [0.9, 0.9, 0.9, 0.9], [0.9, 0.9, 0.9, 0.9])
    wrong = row([4, 5, 6, 2], [4, 7, 6, 2], [1, 2, 1, 1], [0.9, 0.25, 0.8, 0.7], [0.9, 0.70, 0.8, 0.7])
    stats = Accumulator()
    stats.add("x^2", False, perfect, [True, True, True, True], True, False, 3, 3)
    stats.add("x^2", False, wrong, [True, False, False, True], False, False, 3, 3)
    payload = build_payload("checkpoints/hybrid_d/model.pt", "validate", 1, "96x768", 80, stats, {"layout": Accumulator(), "other": Accumulator()})
    summary = payload["overall"]
    assert summary["n"] == 2
    assert summary["content_tokens"] == 8
    assert summary["teacher_forced_content_accuracy"] == 0.875
    assert summary["teacher_forced_content_sequence_exact"] == 0.5
    assert summary["teacher_forced_body_sequence_exact"] == 0.5
    assert summary["greedy_token_exact"] == 0.5
    assert summary["exposure_only"] == 0.0
    assert summary["local_body_failure"] == 0.5
    assert summary["categories"]["structure"]["errors"] == 1
    assert summary["categories"]["symbol"]["errors"] == 0
    assert summary["symbol_kinds"]["letter"]["tokens"] == 2
    assert summary["symbol_kinds"]["digit"]["tokens"] == 2
    assert summary["first_content_error"]["n"] == 1
    assert summary["first_content_error"]["by_category"]["structure"]["share"] == 1.0
    assert summary["first_content_error"]["rank"]["2"] == 1
    assert summary["first_content_error"]["top3_rate"] == 1.0
    assert summary["first_content_error"]["mean_gold_prob"] == 0.25
    assert summary["after_first_break"]["paired_teacher_forced_next_accuracy"] == 1.0
    assert summary["after_first_break"]["paired_greedy_next_accuracy"] == 0.0
    assert summary["after_first_break"]["paired_teacher_forced_accuracy"] == 1.0
    assert summary["after_first_break"]["paired_greedy_accuracy"] == 0.5
    assert summary["teacher_greedy_prefix_agreement"] == 1.0
    assert summary["position_accuracy"]["0-4"]["tokens"] == 6
    assert summary["position_accuracy"]["0-4"]["accuracy"] == 5 / 6
    assert summary["examples"][0]["gold"] == "^"
    assert summary["examples"][0]["pred"] == "_"
    report = format_report(payload)
    assert "body-sequence exact 0.5000" in report
    assert "Exposure only" in report

    space_stats = Accumulator()
    space_pos = row([4, 9, 6, 2], [4, 4, 6, 2], [1, 4, 1, 1], [0.8, 0.1, 0.8, 0.8], [0.8, 0.7, 0.8, 0.8])
    space_stats.add("x 2", False, space_pos, [True, False], False, False, 2, 1)
    space_summary = space_stats.to_dict()
    assert space_summary["teacher_forced_content_sequence_exact"] == 1.0
    assert space_summary["exposure_only"] == 1.0
    assert space_summary["space_run_only_formulas"] == 1
    assert space_summary["first_break"]["by_category"]["space"] == 1
    assert space_summary["first_content_error"]["n"] == 0
    comparison = format_comparison(payload, payload)
    assert "hybrid_d/model.pt" in comparison
    confusion_text = format_confusions(payload)
    assert "structure" in confusion_text
    assert "'^'" in confusion_text and "'_'" in confusion_text
    print("self-check ok")
    print(report)


def format_confusions(payload: dict) -> str:
    """List structure and command substitutions stored in a first-error report."""
    overall = payload.get("overall", payload)
    lines = [
        "Structure and command substitutions.",
        "These are the first content error, not every later token.",
        "A brace or command that renders the same formula is still a different token here.",
        "",
    ]
    grouped = overall.get("first_error_confusions_by_category")
    if isinstance(grouped, dict) and (grouped.get("structure") or grouped.get("command")):
        for name in ("structure", "command"):
            lines.append(name)
            rows = grouped.get(name) or []
            if not rows:
                lines.append("  none")
                continue
            for item in rows:
                lines.append(f"  {item['gold']!r:<18} -> {item['pred']!r:<18} {item['count']}")
            lines.append("")
        return "\n".join(lines).rstrip()
    lines.append("This file has the global top lists only. Category rows are filtered from those lists.")
    lines.append("")
    confusions = overall.get("first_error_confusions") or []
    for name in ("structure", "command"):
        rows = [item for item in confusions if token_category(str(item.get("gold", ""))) == name]
        lines.append(f"{name} among the saved first-error pairs")
        if not rows:
            lines.append("  none in the saved top pairs")
        for item in rows:
            lines.append(f"  {item['gold']!r:<18} -> {item['pred']!r:<18} {item['count']}")
        lines.append("")
    tokens = overall.get("top_tokens") or []
    for name in ("structure", "command"):
        rows = [item for item in tokens if token_category(str(item.get("token", ""))) == name]
        lines.append(f"{name} among the saved high-error tokens")
        if not rows:
            lines.append("  none in the saved top tokens")
        for item in rows:
            lines.append(
                f"  {item['token']!r:<18} errors={item['errors']} "
                f"rate={item['error_rate']:.3f} -> {item['top_prediction']!r}"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def main() -> None:
    args = parse_args()
    if args.self_check:
        self_check()
        return
    if args.confusions:
        payload = json.loads(args.confusions.read_text(encoding="utf-8"))
        print(format_confusions(payload))
        return
    if args.compare:
        left = json.loads(args.compare[0].read_text(encoding="utf-8"))
        right = json.loads(args.compare[1].read_text(encoding="utf-8"))
        print(format_comparison(left, right))
        return
    payload = run_diagnosis(args)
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
