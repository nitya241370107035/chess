"""Exact integer steganography codecs over quantized discrete move priors.

Both codecs operate on identical canonical `(moves, weights)` integer rows
summing to `T` (from `quantize.quantize_probs`):

1. `ArithmeticEncoder` / `ArithmeticDecoder` (precision=62 bits):
   - Encoder maps an infinite MSB-first uniform ciphertext bitstream onto moves
     using range decoding (subdividing `[0, 2**62)` by `cum / T`).
   - Decoder maps moves back to the exact committed bitstream using matching
     range encoding (with E1/E2/E3 carry propagation).
   - Because input bits are ChaCha20-encrypted uniform coin flips, the emitted
     move distribution matches `P_q` up to `O(1 / 2**62)` (~zero KL).

2. `IMECEncoder` / `IMECDecoder` (Iterative Minimum Entropy Coupling,
   Schroeder de Witt et al., ICLR 2023):
   - Maintains `window` active `k`-bit ciphertext blocks (`M = 2**k` symbols).
   - At each ply, selects the active block with highest remaining posterior
     entropy (deterministic tie-break: smallest slot index) — encoder and
     decoder stay in lockstep because posteriors depend only on public moves.
   - Runs exact integer Greedy Minimum Entropy Coupling (Kocaoglu et al., 2017)
     between exact integer posterior `mu` and quantized move prior `q`, scaled
     without losing exactness on `q`:
       `sum_i Gamma[i, j] == q[j] * sum(mu)`  =>  marginal P(Y = j) == q[j] / T
     **exactly** (zero KL divergence against `P_q`).
   - When a block's posterior collapses to a single state (`support == 1`),
     that `k`-bit chunk is committed and replaced with the next fresh chunk.
"""

from __future__ import annotations

import heapq
import math
from typing import Protocol

from cipher import BitCollector, BitStream, prf_u64

# 62-bit arithmetic coding state (safe & super clean with Python arbitrary-precision ints).
AC_BITS = 62
AC_FULL = 1 << AC_BITS
AC_HALF = AC_FULL >> 1
AC_QUARTER = AC_HALF >> 1
AC_THREE_Q = AC_QUARTER * 3


def _cum_table(weights: list[int]) -> list[int]:
    cum = [0]
    acc = 0
    for w in weights:
        acc += w
        cum.append(acc)
    return cum


class StegoEncoder(Protocol):
    def next_move(self, moves: list[str], weights: list[int]) -> str: ...
    def committed_bits(self) -> int: ...


class StegoDecoder(Protocol):
    def feed_move(self, move: str, moves: list[str], weights: list[int]) -> None: ...
    def finalize(self) -> None: ...


# ---------------------------------------------------------------------------
# 1. Arithmetic Coding (Range Decoder as Encoder / Range Encoder as Decoder)
# ---------------------------------------------------------------------------

class ArithmeticEncoder:
    """Encodes an encrypted MSB-first BitStream into moves using integer AC."""

    def __init__(self, stream: BitStream):
        self.stream = stream
        self.low = 0
        self.high = AC_FULL - 1
        self.code = stream.next_bits(AC_BITS)
        self.steps = 0

    def next_move(self, moves: list[str], weights: list[int]) -> str:
        T = sum(weights)
        cum = _cum_table(weights)
        rng = self.high - self.low + 1
        # Locate target symbol such that scaled range contains self.code
        target = ((self.code - self.low + 1) * T - 1) // rng
        # Binary search in cum (skipping zero-weight entries automatically)
        lo_i, hi_i = 0, len(weights) - 1
        while lo_i < hi_i:
            mid = (lo_i + hi_i + 1) >> 1
            if cum[mid] <= target:
                lo_i = mid
            else:
                hi_i = mid - 1
        # Ensure we never pick a zero-weight move
        while weights[lo_i] == 0:
            lo_i += 1
        sym = lo_i
        self.high = self.low + (rng * cum[sym + 1]) // T - 1
        self.low = self.low + (rng * cum[sym]) // T
        self._renormalize()
        self.steps += 1
        return moves[sym]

    def _renormalize(self) -> None:
        while True:
            if self.high < AC_HALF:
                pass
            elif self.low >= AC_HALF:
                self.code -= AC_HALF
                self.low -= AC_HALF
                self.high -= AC_HALF
            elif self.low >= AC_QUARTER and self.high < AC_THREE_Q:
                self.code -= AC_QUARTER
                self.low -= AC_QUARTER
                self.high -= AC_QUARTER
            else:
                break
            self.low = (self.low << 1)
            self.high = (self.high << 1) | 1
            self.code = (self.code << 1) | self.stream.next_bit()

    def committed_bits(self) -> int:
        # Conservative lower bound: every bit shifted out of `low/high` is already unique.
        return max(0, self.stream.bits_read - AC_BITS)


class ArithmeticDecoder:
    """Exact inverse of ArithmeticEncoder."""

    def __init__(self, collector: BitCollector):
        self.collector = collector
        self.low = 0
        self.high = AC_FULL - 1
        self.pending = 0
        self.steps = 0

    def feed_move(self, move: str, moves: list[str], weights: list[int]) -> None:
        sym = moves.index(move)
        if weights[sym] <= 0:
            raise ValueError(f"Move {move!r} has zero quantized weight (mismatch!)")
        T = sum(weights)
        cum = _cum_table(weights)
        rng = self.high - self.low + 1
        self.high = self.low + (rng * cum[sym + 1]) // T - 1
        self.low = self.low + (rng * cum[sym]) // T
        while True:
            if self.high < AC_HALF:
                self._emit(0)
            elif self.low >= AC_HALF:
                self._emit(1)
                self.low -= AC_HALF
                self.high -= AC_HALF
            elif self.low >= AC_QUARTER and self.high < AC_THREE_Q:
                self.pending += 1
                self.low -= AC_QUARTER
                self.high -= AC_QUARTER
            else:
                break
            self.low = self.low << 1
            self.high = (self.high << 1) | 1
        self.steps += 1

    def _emit(self, bit: int) -> None:
        self.collector.push_bit(bit)
        inv = 1 - bit
        for _ in range(self.pending):
            self.collector.push_bit(inv)
        self.pending = 0

    def finalize(self) -> None:
        # Standard termination flush (commits the final midpoint bit).
        self.pending += 1
        if self.low < AC_QUARTER:
            self._emit(0)
        else:
            self._emit(1)


# ---------------------------------------------------------------------------
# 2. Exact Integer Iterative Minimum Entropy Coupling (iMEC)
# ---------------------------------------------------------------------------

def _posterior_entropy(weights: dict[int, int]) -> float:
    s = sum(weights.values())
    if s <= 0 or len(weights) <= 1:
        return 0.0
    h = 0.0
    for w in weights.values():
        if w > 0:
            p = w / s
            h -= p * math.log2(p)
    return h


def _reduce_posterior(post: dict[int, int]) -> dict[int, int]:
    """Strip zeros and divide by GCD (exact, zero rounding error)."""
    nz = {i: w for i, w in post.items() if w > 0}
    if len(nz) <= 1:
        return {k: 1 for k in nz}
    g = math.gcd(*nz.values())
    if g > 1:
        return {i: w // g for i, w in nz.items()}
    return nz


def _greedy_mec_step(
    post: dict[int, int],
    q_weights: list[int],
    secret_idx: int | None = None,
    observed_y: int | None = None,
    rand_u64: int = 0,
) -> tuple[int | None, dict[int, int]]:
    """Run exact integer Greedy Minimum Entropy Coupling between `post` and `q_weights`.

    Both marginals are scaled cleanly to the exact common sum `S = sum(post) * sum(q)`:
      p[i] = post[i] * T
      q[j] = q_weights[j] * S_p

    Tie-breaking is strictly deterministic (smallest index).
    - Encoder mode (`secret_idx is not None`): records Gamma[secret_idx, j], samples
      chosen_y from Gamma[secret_idx, :] using `rand_u64`, then returns posterior
      Gamma[:, chosen_y] (reduced by GCD).
    - Decoder mode (`observed_y is not None`): collects Gamma[i, observed_y] and
      returns it reduced by GCD.
    """
    S_p = sum(post.values())
    T = sum(q_weights)
    if S_p <= 0 or T <= 0:
        raise ValueError("Empty marginal in greedy MEC")

    # Max-heaps of (-weight, index) for O((M + K) log(M + K)) exact greedy MEC
    # (deterministic tie-break: smallest index first, since Python compares tuples lex).
    p_heap = [(-w * T, i) for i, w in post.items() if w > 0]
    q_heap = [(-w * S_p, j) for j, w in enumerate(q_weights) if w > 0]
    heapq.heapify(p_heap)
    heapq.heapify(q_heap)

    row_secret: list[tuple[int, int]] = []
    col_obs: dict[int, int] = {}
    if secret_idx is not None:
        gamma_edges: list[tuple[int, int, int]] = []
        while p_heap and q_heap:
            neg_pw, i = heapq.heappop(p_heap)
            neg_qw, j = heapq.heappop(q_heap)
            pw, qw = -neg_pw, -neg_qw
            g = pw if pw <= qw else qw
            gamma_edges.append((i, j, g))
            if i == secret_idx:
                row_secret.append((j, g))
            if pw > g:
                heapq.heappush(p_heap, (-(pw - g), i))
            if qw > g:
                heapq.heappush(q_heap, (-(qw - g), j))

        row_sum = sum(g for _, g in row_secret)
        if row_sum <= 0:
            raise RuntimeError("Secret index vanished in coupling (bug!)")
        target = (rand_u64 * row_sum) >> 64
        acc = 0
        chosen_y = row_secret[-1][0]
        for j, g in row_secret:
            acc += g
            if target < acc:
                chosen_y = j
                break
        for i, j, g in gamma_edges:
            if j == chosen_y:
                col_obs[i] = col_obs.get(i, 0) + g
        return chosen_y, _reduce_posterior(col_obs)

    assert observed_y is not None
    while p_heap and q_heap:
        neg_pw, i = heapq.heappop(p_heap)
        neg_qw, j = heapq.heappop(q_heap)
        pw, qw = -neg_pw, -neg_qw
        g = pw if pw <= qw else qw
        if j == observed_y:
            col_obs[i] = col_obs.get(i, 0) + g
        if pw > g:
            heapq.heappush(p_heap, (-(pw - g), i))
        if qw > g:
            heapq.heappush(q_heap, (-(qw - g), j))
    if not col_obs:
        raise ValueError(f"Observed move index {observed_y} has zero coupling mass (mismatch!)")
    return observed_y, _reduce_posterior(col_obs)


def _select_active_slot(posteriors: list[dict[int, int]], slot_block_id: list[int], max_lag: int) -> int:
    """Deterministic block selector with zero starvation.

    Normally picks the active slot with highest posterior entropy (optimal
    coupling efficiency). If the oldest unfinished block lags behind the newest
    assigned block by >= max_lag, force focus on the oldest block until it
    collapses — preserving exact D_KL(P_q || P_stego) == 0 while bounding
    in-order buffer lag and guaranteeing fast completion.
    """
    oldest_slot = min(range(len(slot_block_id)), key=lambda idx: slot_block_id[idx])
    if max(slot_block_id) - slot_block_id[oldest_slot] >= max_lag:
        return oldest_slot
    best_slot = 0
    best_h = -1.0
    for idx, post in enumerate(posteriors):
        h = _posterior_entropy(post)
        if h > best_h:
            best_h = h
            best_slot = idx
    return best_slot


class IMECEncoder:
    """Exact integer Iterative Minimum Entropy Coupling encoder."""

    def __init__(self, stream: BitStream, key: bytes, k_bits: int = 8, window: int = 4):
        if k_bits < 1 or k_bits > 16:
            raise ValueError("k_bits must be in 1..16")
        self.stream = stream
        self.key = key
        self.k_bits = k_bits
        self.M = 1 << k_bits
        self.window = window
        self.steps = 0
        self.blocks_committed = 0
        self._next_block_id = window
        self.slot_block_id: list[int] = list(range(window))
        self.max_lag = max(2, 2 * window)
        self.secrets: list[int] = [stream.next_bits(k_bits) for _ in range(window)]
        self.posteriors: list[dict[int, int]] = [{i: 1 for i in range(self.M)} for _ in range(window)]

    def next_move(self, moves: list[str], weights: list[int]) -> str:
        slot = _select_active_slot(self.posteriors, self.slot_block_id, self.max_lag)
        r = prf_u64(self.key, f"step:{self.steps}:slot:{slot}".encode("ascii"))
        y_idx, new_post = _greedy_mec_step(
            self.posteriors[slot],
            weights,
            secret_idx=self.secrets[slot],
            rand_u64=r,
        )
        assert y_idx is not None
        if len(new_post) == 1:
            # Block uniquely determined! Commit and load next k-bit chunk.
            only_val = next(iter(new_post))
            assert only_val == self.secrets[slot]
            self.blocks_committed += 1
            self.slot_block_id[slot] = self._next_block_id
            self._next_block_id += 1
            self.secrets[slot] = self.stream.next_bits(self.k_bits)
            self.posteriors[slot] = {i: 1 for i in range(self.M)}
        else:
            self.posteriors[slot] = new_post
        self.steps += 1
        return moves[y_idx]

    def committed_bits(self) -> int:
        return self.blocks_committed * self.k_bits


class IMECDecoder:
    """Exact inverse of IMECEncoder (with in-order block commit buffer)."""

    def __init__(self, collector: BitCollector, k_bits: int = 8, window: int = 4):
        self.collector = collector
        self.k_bits = k_bits
        self.M = 1 << k_bits
        self.window = window
        self.steps = 0
        # Track global stream order index of each slot's block so out-of-order
        # slot completions reassemble into the exact original bitstream!
        self._next_block_id = window
        self.slot_block_id: list[int] = list(range(window))
        self.max_lag = max(2, 2 * window)
        self.posteriors: list[dict[int, int]] = [{i: 1 for i in range(self.M)} for _ in range(window)]
        self._completed: dict[int, int] = {}
        self._emit_cursor = 0

    def feed_move(self, move: str, moves: list[str], weights: list[int]) -> None:
        y_idx = moves.index(move)
        if weights[y_idx] <= 0:
            raise ValueError(f"Move {move!r} has zero quantized weight (mismatch!)")
        slot = _select_active_slot(self.posteriors, self.slot_block_id, self.max_lag)
        _, new_post = _greedy_mec_step(
            self.posteriors[slot],
            weights,
            observed_y=y_idx,
        )
        if len(new_post) == 1:
            val = next(iter(new_post))
            bid = self.slot_block_id[slot]
            self._completed[bid] = val
            # Flush contiguous completed blocks in original stream order
            while self._emit_cursor in self._completed:
                self.collector.push_bits(self._completed.pop(self._emit_cursor), self.k_bits)
                self._emit_cursor += 1
            self.slot_block_id[slot] = self._next_block_id
            self._next_block_id += 1
            self.posteriors[slot] = {i: 1 for i in range(self.M)}
        else:
            self.posteriors[slot] = new_post
        self.steps += 1

    def finalize(self) -> None:
        # Only contiguous fully collapsed blocks are emitted (never guess partial blocks).
        pass
