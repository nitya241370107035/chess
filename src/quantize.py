"""Deterministic integer quantization of move probability distributions.

Maps floating-point probabilities over legal UCI moves onto exact non-negative
integer weights summing to T (default 2**24 = 16,777,216), sorted canonically
by UCI string with deterministic largest-remainder tie-breaking.

Why T = 2**24 instead of 2**16?
- Quantization resolution is ~6e-8 (vs ~1.5e-5 for 2**16).
- Even in Stage 0, rare real 1900-Elo moves dropped to p = 1.32e-6; T = 2**24
  avoids both clipping real moves and artificially inflating impossible blunders.
- Default allow_zero=True avoids assigning forced non-zero mass to 30+ absurd
  blunders when the model assigns them p < 1 / (2 * T).
"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable

DEFAULT_T = 1 << 24  # 16,777,216


def quantize_probs(
    probs: dict[str, float],
    T: int = DEFAULT_T,
    allow_zero: bool = True,
) -> tuple[list[str], list[int]]:
    """Return (sorted_moves, integer_weights) with sum(integer_weights) == T."""
    if T <= 0:
        raise ValueError("T must be positive")
    moves = sorted(probs.keys())
    if not moves:
        raise ValueError("Cannot quantize empty move distribution")
    n = len(moves)
    if not allow_zero and T < n:
        raise ValueError(f"T={T} < n_moves={n} with allow_zero=False")

    vals = [max(0.0, float(probs[m])) for m in moves]
    total = math.fsum(vals)
    if total <= 0.0:
        # Uniform fallback if caller passes all zeros
        q, r = divmod(T, n)
        weights = [q + (1 if i < r else 0) for i in range(n)]
        return moves, weights

    scaled = [v * (T / total) for v in vals]
    floors = [int(math.floor(x)) for x in scaled]
    if not allow_zero:
        floors = [max(1, w) for w in floors]

    diff = T - sum(floors)
    if diff > 0:
        # Largest fractional remainder; tie-break deterministically by sorted index (ascending UCI)
        order = sorted(range(n), key=lambda i: (-(scaled[i] - math.floor(scaled[i])), i))
        for i in order[:diff]:
            floors[i] += 1
    elif diff < 0:
        # Only possible when allow_zero=False clamped several zeros up to 1.
        # Subtract 1 from largest weights (> 1) deterministically.
        order = sorted(range(n), key=lambda i: (-floors[i], i))
        need = -diff
        for i in order:
            if need == 0:
                break
            take = min(need, floors[i] - 1)
            if take > 0:
                floors[i] -= take
                need -= take
        if need != 0:
            raise RuntimeError("Failed to normalize integer weights")

    assert sum(floors) == T
    return moves, floors


def weights_digest(moves: Iterable[str], weights: Iterable[int]) -> str:
    """Short canonical SHA-256 fingerprint of a quantized row (for cross-machine checks)."""
    h = hashlib.sha256()
    for m, w in zip(moves, weights):
        h.update(f"{m}:{w};".encode("ascii"))
    return h.hexdigest()


def weights_entropy(weights: list[int], T: int | None = None) -> float:
    """Exact Shannon entropy H(P_q) in bits."""
    s = T if T is not None else sum(weights)
    if s <= 0:
        return 0.0
    h = 0.0
    for w in weights:
        if w > 0:
            p = w / s
            h -= p * math.log2(p)
    return h
