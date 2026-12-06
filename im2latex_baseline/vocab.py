"""LaTeX tokenization and vocabulary for the IM2LATEX baseline."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Commands before single-character escapes, then whitespace, then anything else.
TOKEN_RE = re.compile(r"\\[a-zA-Z]+|\\.|[ \t]+|.")
# \label{...} is metadata. It is not drawn in the formula image.
LABEL_RE = re.compile(r"\\label\s*\{[^{}]*\}")

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
SPECIALS = (PAD, BOS, EOS, UNK)


def preprocess_formula(formula: str) -> str:
    """Clean record artifacts without changing the math itself.

    The formula list is split on newlines only. A few records still contain
    carriage returns or tabs, which are treated as ordinary spaces.
    """
    formula = formula.replace("\r", " ").replace("\t", " ")
    formula = LABEL_RE.sub(" ", formula)
    formula = re.sub(r"[ ]{2,}", " ", formula)
    return formula.strip()


def tokenize_latex(formula: str) -> list[str]:
    formula = preprocess_formula(formula)
    if not formula:
        return []
    return TOKEN_RE.findall(formula)


def content_tokens(tokens: list[str]) -> list[str]:
    """Drop whitespace tokens for edit distance after normalization."""
    return [token for token in tokens if token.strip()]


@dataclass
class Vocab:
    itos: list[str]

    def __post_init__(self) -> None:
        self.stoi = {token: index for index, token in enumerate(self.itos)}
        self.pad = self.stoi[PAD]
        self.bos = self.stoi[BOS]
        self.eos = self.stoi[EOS]
        self.unk = self.stoi[UNK]

    @classmethod
    def build(cls, token_sequences: list[list[str]]) -> Vocab:
        seen: dict[str, None] = {}
        for sequence in token_sequences:
            for token in sequence:
                if token not in seen and token not in SPECIALS:
                    seen[token] = None
        return cls(list(SPECIALS) + list(seen))

    @classmethod
    def from_list(cls, tokens: list[str]) -> Vocab:
        return cls(list(tokens))

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str]) -> list[int]:
        unk = self.unk
        stoi = self.stoi
        return [stoi.get(token, unk) for token in tokens]

    def detokenize(self, ids: list[int]) -> str:
        pieces: list[str] = []
        for index in ids:
            if index == self.eos:
                break
            if index in (self.pad, self.bos):
                continue
            pieces.append(self.itos[index] if 0 <= index < len(self.itos) else UNK)
        return "".join(pieces)
