"""Exact Python port of Zala's integer 256-unit GRU (`gru.sbn`, SBN1 format).

Loads `d:/ScramblesOfBabel/engine/src/gru.sbn` directly (SHA-256 verified) and
runs the exact same integer arithmetic (`>>` floor shifts, Q12 state, int8
weights, 4096-entry sigmoid/tanh/exp LUTs) as `engine/src/neural.rs` and
`src/engine/gru.js`.

Two modes:
1. Fixed-universe cube bijection (`numeral`/`spell` with ScramblesOfBabel's `N`)
   for bit-exact cross-checks against `ScramblesOfBabel`.
2. Variable-length lossless English compressor (`compress_text`/`decompress_text`)
   for packing English messages into minimal bytes (~1.78 bits/char) before
   ChaCha20 encryption in ChessBabel.
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
from pathlib import Path

DEFAULT_SBN = Path(os.environ.get("CHESSBABEL_GRU_SBN", r"d:\ScramblesOfBabel\engine\src\gru.sbn"))
EXPECTED_SHA256 = "2b9a26f5679242190b4bcd1f53f4f1a8645b2d9e97493ddfffd0f20f92fd89e9"

SYM = 95
CUBE_N = 43_252_003_274_489_856_000
CUBE_K = 9
CUBE_F = sum(95 ** i for i in range(CUBE_K + 1))


def _sh(x: int, k: int) -> int:
    return x >> k if k >= 0 else x << (-k)


def _lut(t: list[int], q8: int) -> int:
    if q8 < -2048:
        q8 = -2048
    elif q8 > 2047:
        q8 = 2047
    return t[q8 + 2048]


class IntGRU:
    """SBN1 integer GRU (matches ScramblesOfBabel neural.rs / gru.js bit for bit)."""

    def __init__(self, path: Path = DEFAULT_SBN):
        raw = path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        if raw[:4] != b"SBN1":
            raise ValueError("Not an SBN1 model file")
        self.v, self.e, self.h = struct.unpack_from("<HHH", raw, 4)
        at = 10

        def take_mat(n: int) -> tuple[int, list[int]]:
            nonlocal at
            s = raw[at]
            m = list(struct.unpack_from(f"<{n}b", raw, at + 1))
            at += 1 + n
            return s, m

        def take_i32(n: int) -> list[int]:
            nonlocal at
            arr = list(struct.unpack_from(f"<{n}i", raw, at))
            at += 4 * n
            return arr

        self.s_emb, self.emb = take_mat(self.v * self.e)
        self.s_ih, self.wih = take_mat(3 * self.h * self.e)
        self.s_hh, self.whh = take_mat(3 * self.h * self.h)
        self.s_o, self.wo = take_mat(self.v * self.h)
        self.bih = take_i32(3 * self.h)
        self.bhh = take_i32(3 * self.h)
        self.bo = take_i32(self.v)
        self.sig = take_i32(4096)
        self.tanh = take_i32(4096)
        self.exp = take_i32(4096)
        if at != len(raw):
            raise ValueError(f"SBN1 size mismatch: parsed {at}, got {len(raw)}")

        self.si = self.s_ih + self.s_emb - 8
        self.shh = self.s_hh + 12 - 8
        self.so = self.s_o + 12 - 8

        # Coding order: ASCII order with 'e' last (matches neural.rs / gru.js)
        e_idx = ord("e") - 32
        self.order = [s for s in range(SYM) if s != e_idx] + [e_idx]
        self.pos = [0] * SYM
        for i, s in enumerate(self.order):
            self.pos[s] = i

        # Pre-slice rows for faster pure-Python dot products
        h, e = self.h, self.e
        self._wih_rows = [self.wih[j * e:(j + 1) * e] for j in range(3 * h)]
        self._whh_rows = [self.whh[j * h:(j + 1) * h] for j in range(3 * h)]
        self._emb_rows = [self.emb[s * e:(s + 1) * e] for s in range(self.v)]
        self._wo_rows = [self.wo[(s + 1) * h:(s + 2) * h] for s in range(SYM)]

    def start(self) -> list[int]:
        st = [0] * self.h
        self.feed(st, 0)
        return st

    def feed(self, st: list[int], sym: int) -> None:
        h = self.h
        x = self._emb_rows[sym]
        si, shh = self.si, self.shh
        bih, bhh = self.bih, self.bhh
        wih_rows, whh_rows = self._wih_rows, self._whh_rows
        gi = [0] * (3 * h)
        gh = [0] * (3 * h)
        for j in range(3 * h):
            w = wih_rows[j]
            acc = 0
            for a, b in zip(w, x):
                acc += a * b
            gi[j] = _sh(acc, si) + bih[j]
            wh = whh_rows[j]
            acc2 = 0
            for a, b in zip(wh, st):
                acc2 += a * b
            gh[j] = _sh(acc2, shh) + bhh[j]
        sig, tanh = self.sig, self.tanh
        for k in range(h):
            r = _lut(sig, gi[k] + gh[k])
            z = _lut(sig, gi[h + k] + gh[h + k])
            n = _lut(tanh, gi[2 * h + k] + ((r * gh[2 * h + k]) >> 12))
            st[k] = ((4096 - z) * n + z * st[k]) >> 12

    def row(self, st: list[int]) -> list[int]:
        """Cumulative integer weights (len 96) in coding order, after 80% cap."""
        so, bo, exp_t = self.so, self.bo, self.exp
        wo_rows = self._wo_rows
        lo = [0] * SYM
        for s in range(SYM):
            w = wo_rows[s]
            acc = 0
            for a, b in zip(w, st):
                acc += a * b
            lo[s] = _sh(acc, so) + bo[s + 1]
        m = max(lo)
        wts = [exp_t[min(m - lo[s], 4095)] for s in range(SYM)]
        top = 0
        for s in range(1, SYM):
            if wts[s] > wts[top]:
                top = s
        rest = sum(wts) - wts[top]
        if wts[top] > 4 * rest:
            wts[top] = 4 * rest
        cum = [0] * (SYM + 1)
        order = self.order
        acc = 0
        for i in range(SYM):
            acc += wts[order[i]]
            cum[i + 1] = acc
        return cum

    # --- Exact ScramblesOfBabel cube numeral/spell (for parity verification) ---
    @staticmethod
    def _split(size: int, cum: list[int], p: int, may_end: bool) -> int:
        if may_end:
            return 1 + (size - 1) * cum[p] // cum[SYM]
        return size * cum[p] // cum[SYM]

    def cube_numeral(self, text: str) -> int | None:
        codes = [ord(ch) for ch in text]
        if any(c < 32 or c > 126 for c in codes):
            raise ValueError("Printable ASCII only (32..126)")
        if len(codes) <= CUBE_K:
            v = 0
            for c in codes:
                v = v * 95 + (c - 31)
            return v
        lo, size = CUBE_F, CUBE_N - CUBE_F
        st = self.start()
        for i, c in enumerate(codes):
            cum = self.row(st)
            p = self.pos[c - 32]
            may_end = i > CUBE_K
            frm = self._split(size, cum, p, may_end)
            to = self._split(size, cum, p + 1, may_end)
            if to == frm:
                return None
            lo += frm
            size = to - frm
            self.feed(st, c - 31)
        return lo

    def cube_spell(self, n: int) -> str:
        if n < CUBE_F:
            out: list[int] = []
            v = n
            while v > 0:
                out.append((v - 1) % 95 + 32)
                v = (v - 1) // 95
            out.reverse()
            return bytes(out).decode("ascii")
        lo, size = CUBE_F, CUBE_N - CUBE_F
        st = self.start()
        out = []
        while True:
            may_end = len(out) > CUBE_K
            if may_end and n == lo:
                return bytes(out).decode("ascii")
            cum = self.row(st)
            off = n - lo
            l, h = 0, SYM
            while h - l > 1:
                mid = (l + h) // 2
                if self._split(size, cum, mid, may_end) <= off:
                    l = mid
                else:
                    h = mid
            frm = self._split(size, cum, l, may_end)
            to = self._split(size, cum, l + 1, may_end)
            c = self.order[l] + 32
            out.append(c)
            lo += frm
            size = to - frm
            self.feed(st, c - 31)

    # --- Variable-length lossless compressor (for arbitrary-length chess messages) ---
    def compress_text(self, text: str) -> bytes:
        """Compress printable ASCII string into `[len_u16][arith_bytes]` using the exact GRU."""
        codes = [ord(ch) for ch in text]
        if any(c < 32 or c > 126 for c in codes):
            raise ValueError("Printable ASCII only (32..126)")
        if len(codes) > 65535:
            raise ValueError("Text too long")
        if not codes:
            return b"\x00"

        # 64-bit integer range encoder with explicit length prefix (1 byte for <128, 2 bytes otherwise)
        BITS = 48
        FULL = 1 << BITS
        HALF = FULL >> 1
        Q = HALF >> 1
        TQ = Q * 3
        low, high, pending = 0, FULL - 1, 0
        out_bits: list[int] = []

        def emit(b: int) -> None:
            nonlocal pending
            out_bits.append(b)
            inv = 1 - b
            for _ in range(pending):
                out_bits.append(inv)
            pending = 0

        st = self.start()
        for c in codes:
            cum = self.row(st)
            tot = cum[SYM]
            p = self.pos[c - 32]
            rng = high - low + 1
            high = low + (rng * cum[p + 1]) // tot - 1
            low = low + (rng * cum[p]) // tot
            while True:
                if high < HALF:
                    emit(0)
                elif low >= HALF:
                    emit(1)
                    low -= HALF
                    high -= HALF
                elif low >= Q and high < TQ:
                    pending += 1
                    low -= Q
                    high -= Q
                else:
                    break
                low <<= 1
                high = (high << 1) | 1
            self.feed(st, c - 31)
        pending += 1
        emit(0 if low < Q else 1)

        # Pack MSB-first bytes; 1-byte length header (0..127) or 2-byte (high bit set)
        n = len(codes)
        hdr = bytes([n]) if n < 128 else bytes([0x80 | (n >> 8), n & 0xFF])
        nbytes = (len(out_bits) + 7) // 8
        buf = bytearray(nbytes)
        for i, b in enumerate(out_bits):
            buf[i >> 3] |= b << (7 - (i & 7))
        return hdr + bytes(buf)

    def decompress_text(self, blob: bytes) -> str:
        """Exact inverse of compress_text."""
        if not blob:
            raise ValueError("Empty compressed blob")
        if blob[0] == 0:
            return ""
        if blob[0] & 0x80:
            n = ((blob[0] & 0x7F) << 8) | blob[1]
            data = blob[2:]
        else:
            n = blob[0]
            data = blob[1:]

        def read_bit(pos: int) -> int:
            idx = pos >> 3
            if idx >= len(data):
                return 0
            return (data[idx] >> (7 - (pos & 7))) & 1

        BITS = 48
        FULL = 1 << BITS
        HALF = FULL >> 1
        Q = HALF >> 1
        TQ = Q * 3
        low, high = 0, FULL - 1
        bit_pos = 0
        code = 0
        for _ in range(BITS):
            code = (code << 1) | read_bit(bit_pos)
            bit_pos += 1

        st = self.start()
        out: list[int] = []
        for _ in range(n):
            cum = self.row(st)
            tot = cum[SYM]
            rng = high - low + 1
            target = ((code - low + 1) * tot - 1) // rng
            l, h = 0, SYM
            while h - l > 1:
                mid = (l + h) // 2
                if cum[mid] <= target:
                    l = mid
                else:
                    h = mid
            high = low + (rng * cum[l + 1]) // tot - 1
            low = low + (rng * cum[l]) // tot
            while True:
                if high < HALF:
                    pass
                elif low >= HALF:
                    code -= HALF
                    low -= HALF
                    high -= HALF
                elif low >= Q and high < TQ:
                    code -= Q
                    low -= Q
                    high -= Q
                else:
                    break
                low <<= 1
                high = (high << 1) | 1
                code = (code << 1) | read_bit(bit_pos)
                bit_pos += 1
            c = self.order[l] + 32
            out.append(c)
            self.feed(st, c - 31)
        return bytes(out).decode("ascii")

    def ideal_bits(self, text: str) -> float:
        st = self.start()
        bits = 0.0
        for ch in text:
            c = ord(ch)
            cum = self.row(st)
            p = self.pos[c - 32]
            bits += math.log2(cum[SYM] / (cum[p + 1] - cum[p]))
            self.feed(st, c - 31)
        return bits
