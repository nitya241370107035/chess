"""Pure-Python RFC 8439 ChaCha20 stream cipher + message framing.

Dependency-free and integer-only so every OS/architecture gets identical
keystream bytes. Framing uses a 2-byte big-endian byte length prefix inside
the encrypted stream; after the framed message ends, the sender continues
pulling keystream bytes as cryptographically uniform padding so games end
naturally rather than leaking message length.
"""

from __future__ import annotations

import hashlib
import struct

CONSTANTS = (0x61707865, 0x3320646E, 0x79622D32, 0x6B206574)


def _rotl32(v: int, n: int) -> int:
    return ((v << n) & 0xFFFFFFFF) | (v >> (32 - n))


def _qr(s: list[int], a: int, b: int, c: int, d: int) -> None:
    s[a] = (s[a] + s[b]) & 0xFFFFFFFF
    s[d] ^= s[a]
    s[d] = _rotl32(s[d], 16)
    s[c] = (s[c] + s[d]) & 0xFFFFFFFF
    s[b] ^= s[c]
    s[b] = _rotl32(s[b], 12)
    s[a] = (s[a] + s[b]) & 0xFFFFFFFF
    s[d] ^= s[a]
    s[d] = _rotl32(s[d], 8)
    s[c] = (s[c] + s[d]) & 0xFFFFFFFF
    s[b] ^= s[c]
    s[b] = _rotl32(s[b], 7)


def chacha20_block(key: bytes, counter: int, nonce: bytes) -> bytes:
    """RFC 8439 ChaCha20 block function (32-byte key, 12-byte nonce)."""
    if len(key) != 32:
        raise ValueError("ChaCha20 key must be 32 bytes")
    if len(nonce) != 12:
        raise ValueError("ChaCha20 nonce must be 12 bytes")
    state = list(CONSTANTS)
    state.extend(struct.unpack("<8I", key))
    state.append(counter & 0xFFFFFFFF)
    state.extend(struct.unpack("<3I", nonce))
    w = state.copy()
    for _ in range(10):
        _qr(w, 0, 4, 8, 12)
        _qr(w, 1, 5, 9, 13)
        _qr(w, 2, 6, 10, 14)
        _qr(w, 3, 7, 11, 15)
        _qr(w, 0, 5, 10, 15)
        _qr(w, 1, 6, 11, 12)
        _qr(w, 2, 7, 8, 13)
        _qr(w, 3, 4, 9, 14)
    out = [(w[i] + state[i]) & 0xFFFFFFFF for i in range(16)]
    return struct.pack("<16I", *out)


def chacha20_keystream(key: bytes, nonce: bytes, nbytes: int, initial_counter: int = 1) -> bytes:
    chunks = []
    ctr = initial_counter
    rem = nbytes
    while rem > 0:
        blk = chacha20_block(key, ctr, nonce)
        chunks.append(blk[:rem])
        rem -= len(blk)
        ctr += 1
    return b"".join(chunks)


def chacha20_xor(key: bytes, nonce: bytes, data: bytes, initial_counter: int = 1) -> bytes:
    ks = chacha20_keystream(key, nonce, len(data), initial_counter=initial_counter)
    return bytes(a ^ b for a, b in zip(data, ks))


def derive_key(passphrase: str | bytes) -> bytes:
    """Derive a 32-byte key from a passphrase (use bytes directly if already 32 bytes)."""
    if isinstance(passphrase, bytes) and len(passphrase) == 32:
        return passphrase
    raw = passphrase.encode("utf-8") if isinstance(passphrase, str) else passphrase
    return hashlib.sha256(b"ChessBabel-v2|" + raw).digest()


def derive_nonce(game_index: int = 0, label: bytes = b"") -> bytes:
    """Deterministic 12-byte nonce per game index (never reuse key+nonce across messages)."""
    return hashlib.sha256(b"CB-nonce|" + struct.pack(">Q", game_index) + label).digest()[:12]


class BitStream:
    """Infinite MSB-first bit source backed by an encrypted payload + ChaCha20 padding."""

    def __init__(self, payload: bytes, key: bytes, nonce: bytes, initial_counter: int = 1):
        self.key = key
        self.nonce = nonce
        self.ctr = initial_counter
        self.framed_len = len(payload) + 2
        if len(payload) > 65535:
            raise ValueError("Single-packet payload exceeds 65535 bytes")
        self.plain = struct.pack(">H", len(payload)) + payload
        self._buf = bytearray()
        self._byte_pos = 0
        self._bit_pos = 0  # total bits read

    def _ensure_byte(self, idx: int) -> int:
        while idx >= len(self._buf):
            blk = chacha20_block(self.key, self.ctr, self.nonce)
            self.ctr += 1
            start = len(self._buf)
            for j, kb in enumerate(blk):
                pos = start + j
                # After the framed payload, emit pure ChaCha20 keystream as uniform padding.
                pb = self.plain[pos] if pos < len(self.plain) else 0
                self._buf.append(pb ^ kb)
        return self._buf[idx]

    def next_bit(self) -> int:
        byte_idx = self._bit_pos >> 3
        bit_off = 7 - (self._bit_pos & 7)
        self._bit_pos += 1
        return (self._ensure_byte(byte_idx) >> bit_off) & 1

    def next_bits(self, k: int) -> int:
        val = 0
        for _ in range(k):
            val = (val << 1) | self.next_bit()
        return val

    @property
    def bits_read(self) -> int:
        return self._bit_pos


class BitCollector:
    """Collects MSB-first bits into bytes and decrypts framed [u16_be len][payload]."""

    def __init__(self, key: bytes, nonce: bytes, initial_counter: int = 1):
        self.key = key
        self.nonce = nonce
        self.ctr = initial_counter
        self.bits: list[int] = []

    def push_bit(self, b: int) -> None:
        self.bits.append(b & 1)

    def push_bits(self, val: int, k: int) -> None:
        for shift in range(k - 1, -1, -1):
            self.bits.append((val >> shift) & 1)

    @property
    def num_bytes(self) -> int:
        return len(self.bits) >> 3

    def to_bytes(self) -> bytes:
        n = self.num_bytes
        out = bytearray(n)
        for i in range(n):
            v = 0
            base = i << 3
            for j in range(8):
                v = (v << 1) | self.bits[base + j]
            out[i] = v
        return bytes(out)

    def try_decode_framed(self) -> bytes | None:
        """Return decrypted payload if enough committed bytes exist, else None."""
        raw = self.to_bytes()
        if len(raw) < 2:
            return None
        hdr = chacha20_xor(self.key, self.nonce, raw[:2], initial_counter=self.ctr)
        plen = struct.unpack(">H", hdr)[0]
        if len(raw) < 2 + plen:
            return None
        plain = chacha20_xor(self.key, self.nonce, raw[: 2 + plen], initial_counter=self.ctr)
        return plain[2:]


def prf_u64(key: bytes, tag: bytes) -> int:
    """Deterministic 64-bit pseudorandom integer for iMEC conditional sampling."""
    return struct.unpack(">Q", hashlib.sha256(key + b"|iMEC|" + tag).digest()[:8])[0]
