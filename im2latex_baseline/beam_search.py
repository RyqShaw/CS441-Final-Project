"""Beam search for a finished image-to-LaTeX model.

Width 1 follows the same argmax path as ``Im2LatexModel.generate``. Wider
beams keep that many prefixes. A finished prefix stays in the beam with a
frozen score, so a short early EOS can crowd out a longer formula.

The length penalty is the GNMT penalty. Alpha 0 leaves the sum of token
log probabilities unchanged. A positive alpha divides that sum by
``((5 + length) / 6) ** alpha``, which makes a long negative score less
negative and therefore lets longer prefixes survive.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def gnmt_penalty(lengths: torch.Tensor, alpha: float) -> torch.Tensor:
    """Wu et al. 2016 length penalty. Alpha 0 is identically 1."""
    if alpha == 0.0:
        return torch.ones(lengths.shape, dtype=torch.float32, device=lengths.device)
    return ((5.0 + lengths.float()) / 6.0) ** alpha


def penalized_score(raw_logprob: float, length: int, alpha: float) -> float:
    if length <= 0:
        return raw_logprob
    penalty = ((5.0 + length) / 6.0) ** alpha
    return raw_logprob / penalty


def trim_at_eos(ids: list[int], eos_id: int) -> list[int]:
    if eos_id in ids:
        return ids[: ids.index(eos_id) + 1]
    return list(ids)


def beam_candidates(
    model,
    memory: torch.Tensor,
    memory_pad: torch.Tensor,
    bos_id: int,
    eos_id: int,
    max_tokens: int,
    beam_size: int,
    length_alpha: float,
) -> list[list[tuple[list[int], float]]]:
    """Return every surviving hypothesis, best score first.

    Each entry is the token ids without BOS, trimmed at the first EOS, and the
    raw sum of log probabilities. The first hypothesis is the one selected by
    the length penalty, with the lower beam slot winning a tie.
    """
    if beam_size < 1:
        raise ValueError("beam_size must be positive")
    batch, _source, _dim = memory.shape
    device = memory.device
    memory_beam = memory.unsqueeze(1).expand(-1, beam_size, -1, -1).reshape(batch * beam_size, memory.size(1), memory.size(2))
    pad_beam = memory_pad.unsqueeze(1).expand(-1, beam_size, -1).reshape(batch * beam_size, memory_pad.size(1))
    scores = memory.new_zeros(batch, beam_size)
    scores[:, 1:] = float("-inf")
    lengths = torch.zeros(batch, beam_size, dtype=torch.long, device=device)
    done = torch.zeros(batch, beam_size, dtype=torch.bool, device=device)
    tokens = torch.full((batch, beam_size, 1), bos_id, dtype=torch.long, device=device)

    for _ in range(max_tokens + 1):
        if bool(done.all()):
            break
        flat_tokens = tokens.reshape(batch * beam_size, tokens.size(-1))
        logits = model.decode(memory_beam, flat_tokens, pad_beam)
        log_probs = F.log_softmax(logits[:, -1], dim=-1).view(batch, beam_size, -1)
        vocab = log_probs.size(-1)
        add = log_probs.masked_fill(done.unsqueeze(-1), float("-inf"))
        eos_column = add[:, :, eos_id]
        add[:, :, eos_id] = torch.where(done, torch.zeros_like(eos_column), eos_column)
        raw = scores.unsqueeze(-1) + add
        step_length = torch.where(done.unsqueeze(-1), lengths.unsqueeze(-1), lengths.unsqueeze(-1) + 1)
        rank = raw / gnmt_penalty(step_length, length_alpha)
        _best, chosen = torch.topk(rank.view(batch, beam_size * vocab), beam_size, dim=-1)
        parent = torch.div(chosen, vocab, rounding_mode="floor")
        nxt = chosen.remainder(vocab)
        chosen_raw = raw.view(batch, beam_size * vocab).gather(1, chosen)
        parent_done = done.gather(1, parent)
        parent_length = lengths.gather(1, parent)
        lengths = torch.where(parent_done, parent_length, parent_length + 1)
        done = parent_done | nxt.eq(eos_id)
        gathered = tokens.gather(1, parent.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))
        tokens = torch.cat([gathered, nxt.unsqueeze(-1)], dim=-1)
        scores = chosen_raw

    final = scores / gnmt_penalty(lengths, length_alpha)
    tokens_cpu = tokens.tolist()
    ranked: list[list[tuple[list[int], float]]] = []
    for row in range(batch):
        hypotheses = []
        for slot in range(beam_size):
            raw = float(scores[row, slot])
            if not math.isfinite(raw):
                continue
            hypotheses.append((float(final[row, slot]), slot, trim_at_eos(tokens_cpu[row][slot][1:], eos_id), raw))
        hypotheses.sort(key=lambda item: (-item[0], item[1]))
        if not hypotheses:
            raise RuntimeError("beam search produced no finite hypothesis")
        ranked.append([(ids, raw) for _penalized, _slot, ids, raw in hypotheses])
    return ranked


def beam_search(
    model,
    memory: torch.Tensor,
    memory_pad: torch.Tensor,
    bos_id: int,
    eos_id: int,
    max_tokens: int,
    beam_size: int,
    length_alpha: float,
) -> tuple[list[list[int]], list[float]]:
    """Decode one encoded batch.

    Returns each image's best token ids, without the BOS and trimmed at the
    first EOS, plus the raw sum of log probabilities of that prefix. The raw
    sum is not divided by the length penalty.
    """
    ranked = beam_candidates(
        model,
        memory,
        memory_pad,
        bos_id,
        eos_id,
        max_tokens,
        beam_size,
        length_alpha,
    )
    return [row[0][0] for row in ranked], [row[0][1] for row in ranked]
