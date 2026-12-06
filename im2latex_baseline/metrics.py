"""Evaluation metrics for predicted LaTeX.

Exact match uses whitespace-collapsed strings. Token edit distance uses the
same tokenizer as training, with whitespace tokens removed, so spacing
differences are not counted as symbol errors.
"""

from __future__ import annotations

import re

from im2latex_baseline.render_match import render_equivalent
from im2latex_baseline.vocab import content_tokens, tokenize_latex

NORMALIZATION = (
    "String exact match compares strings after stripping ends, converting tabs "
    "and carriage returns to spaces, and collapsing repeated whitespace. "
    "Token exact match and token edit distance use the training tokenizer with "
    "whitespace tokens removed. Token exact match ignores spacing, including "
    "spaces that matter inside \\text{...}."
)

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_latex(formula: str) -> str:
    formula = formula.replace("\r", " ").replace("\t", " ")
    formula = _WHITESPACE_RE.sub(" ", formula)
    return formula.strip()


def levenshtein(left: list[str], right: list[str]) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, left_token in enumerate(left, start=1):
        current = [i]
        for j, right_token in enumerate(right, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            substitute = previous[j - 1] + (left_token != right_token)
            current.append(min(insert, delete, substitute))
        previous = current
    return previous[-1]


def score_pair(reference: str, prediction: str) -> dict[str, float | int | bool]:
    ref_norm = normalize_latex(reference)
    pred_norm = normalize_latex(prediction)
    ref_tokens = content_tokens(tokenize_latex(ref_norm))
    pred_tokens = content_tokens(tokenize_latex(pred_norm))
    distance = levenshtein(pred_tokens, ref_tokens)
    denom = max(len(ref_tokens), 1)
    return {
        "exact": ref_norm == pred_norm,
        "token_exact": ref_tokens == pred_tokens,
        "render_match": render_equivalent(reference, prediction),
        "edit_distance": distance,
        "normalized_edit": distance / denom,
    }


def summarize(pairs: list[tuple[str, str]]) -> dict[str, float | int]:
    if not pairs:
        return {
            "n": 0,
            "exact_match": 0.0,
            "token_exact_match": 0.0,
            "render_match": 0.0,
            "mean_token_edit_distance": 0.0,
            "mean_normalized_edit_distance": 0.0,
        }
    exact = 0
    token_exact = 0
    render_match = 0
    edit = 0.0
    normalized = 0.0
    for reference, prediction in pairs:
        scored = score_pair(reference, prediction)
        exact += int(scored["exact"])
        token_exact += int(scored["token_exact"])
        render_match += int(scored["render_match"])
        edit += float(scored["edit_distance"])
        normalized += float(scored["normalized_edit"])
    n = len(pairs)
    return {
        "n": n,
        "exact_match": exact / n,
        "token_exact_match": token_exact / n,
        "render_match": render_match / n,
        "mean_token_edit_distance": edit / n,
        "mean_normalized_edit_distance": normalized / n,
    }
