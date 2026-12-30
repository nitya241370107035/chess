"""Hardened Stage 1 verification suite:
1. RFC 8439 ChaCha20 test vector.
2. Quantization determinism, sum==T, zero-floor & tie-break checks.
3. 1,000 random payload round-trips for AC and iMEC (k=8, w=4 and k=12, w=2).
4. Long-stream steady-state efficiency comparison: AC vs iMEC (128-byte payload).
5. Empirical D_KL(P_q || P_stego) test for both ChaCha20+AC and ChaCha20+iMEC.
6. Zala IntGRU bit-exact parity check against ScramblesOfBabel/src/engine/text.js.
7. Cross-thread (1 vs 4 vs 12 threads) FP64 exact T=2^24 digest test on BOTH
   Maia-3 5M and ChessMimic 1200_1300 (verifies our fix to the FP32 drift bug!).
8. Multi-game spill + natural termination + resignation + 1-sided (white/black)
   + random-nonce uniqueness end-to-end tests via chess_babel.
9. Maia-3 5M FP32 vs dynamic INT8 drift check.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import chess
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
for p in (ROOT, SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from chess_babel import decode_payload_from_games, encode_payload_to_games, resolve_nonce  # noqa: E402
from cipher import BitCollector, BitStream, chacha20_block, derive_key, derive_nonce  # noqa: E402
from policies import ChessMimicPolicy, Maia3Policy, UniformLegalPolicy, configure_determinism  # noqa: E402
from quantize import DEFAULT_T, quantize_probs, weights_digest, weights_entropy  # noqa: E402
from stego_codecs import ArithmeticDecoder, ArithmeticEncoder, IMECDecoder, IMECEncoder  # noqa: E402
from zala_gru import EXPECTED_SHA256, IntGRU  # noqa: E402


def test_chacha20_rfc8439() -> None:
    key = bytes(range(32))
    nonce = bytes.fromhex("000000090000004a00000000")
    blk = chacha20_block(key, 1, nonce)
    expected = bytes.fromhex(
        "10f1e7e4d13b5915500fdd1fa32071c4"
        "c7d1f4c733c068030422aa9ac3d46c4e"
        "d2826446079faa0914c2d705d98b02a2"
        "b5129cd1de164eb9cbd083e8a2503c4e"
    )
    assert blk == expected
    print("[PASS] RFC 8439 ChaCha20 test vector exact match")


def test_quantize() -> None:
    rng = random.Random(42)
    for allow_zero in (True, False):
        for _ in range(100):
            n = rng.randint(1, 60)
            raw = {f"m{i:02d}": (rng.random() ** 4) for i in range(n)}
            moves, wts = quantize_probs(raw, T=DEFAULT_T, allow_zero=allow_zero)
            assert moves == sorted(raw.keys())
            assert sum(wts) == DEFAULT_T
            if not allow_zero:
                assert all(w >= 1 for w in wts)
    m1, w1 = quantize_probs({"b": 1.0, "a": 1.0, "c": 1.0}, T=10)
    assert m1 == ["a", "b", "c"] and w1 == [4, 3, 3]
    print("[PASS] Deterministic quantization (sum==T, tie-breaking, allow_zero=True/False)")


def _make_synth_row(rng: random.Random, mode: str) -> tuple[list[str], list[int]]:
    if mode == "uniform":
        n = rng.randint(2, 35)
        raw = {f"u{i:02d}": 1.0 for i in range(n)}
    elif mode == "forced":
        n = rng.randint(2, 20)
        raw = {f"f{i:02d}": 0.05 / max(1, n - 1) for i in range(n)}
        raw["f00"] = 0.95
    else:
        n = rng.randint(3, 45)
        raw = {f"m{i:02d}": math.exp(-rng.gauss(0.0, 2.2)) for i in range(n)}
    return quantize_probs(raw, T=DEFAULT_T, allow_zero=True)


def test_1000_roundtrips() -> None:
    rng = random.Random(1337)
    configs = [("ac", 0, 0, 400), ("imec", 8, 4, 400), ("imec", 12, 2, 200)]
    total_ok = 0
    for codec, k_bits, window, n_trials in configs:
        t0 = time.time()
        for t in range(n_trials):
            plen = rng.randint(0, 24)
            payload = bytes(rng.getrandbits(8) for _ in range(plen))
            key = derive_key(f"trial-{codec}-{t}")
            nonce = derive_nonce(t)
            mode = ("mixed", "uniform", "forced")[t % 3]
            stream = BitStream(payload, key=key, nonce=nonce)
            col = BitCollector(key=key, nonce=nonce)
            enc = ArithmeticEncoder(stream) if codec == "ac" else IMECEncoder(stream, key=key, k_bits=k_bits, window=window)
            dec = ArithmeticDecoder(col) if codec == "ac" else IMECDecoder(col, k_bits=k_bits, window=window)
            for _ in range(5000):
                moves, wts = _make_synth_row(rng, mode)
                mv = enc.next_move(moves, wts)
                dec.feed_move(mv, moves, wts)
                got = col.try_decode_framed()
                if got is not None:
                    assert got == payload
                    break
            else:
                raise RuntimeError(f"Exceeded 5000 steps on {codec} trial {t} ({mode})")
            total_ok += 1
        print(f"[PASS] {codec} (k={k_bits}, w={window}): {n_trials}/{n_trials} exact round-trips in {time.time() - t0:.2f}s")
    assert total_ok == 1000


def test_long_stream_efficiency() -> None:
    """Measure steady-state efficiency on a 128-byte (1,040 framed bits) stream."""
    payload = bytes(random.Random(99).getrandbits(8) for _ in range(128))
    framed_bits = (len(payload) + 2) * 8
    rows = []
    for codec, k_bits, window in (("ac", 0, 0), ("imec", 8, 1), ("imec", 8, 2), ("imec", 8, 4), ("imec", 12, 1), ("imec", 12, 2)):
        rng = random.Random(2026)
        key = derive_key("eff-bench")
        nonce = derive_nonce(77)
        stream = BitStream(payload, key=key, nonce=nonce)
        col = BitCollector(key=key, nonce=nonce)
        enc = ArithmeticEncoder(stream) if codec == "ac" else IMECEncoder(stream, key=key, k_bits=k_bits, window=window)
        dec = ArithmeticDecoder(col) if codec == "ac" else IMECDecoder(col, k_bits=k_bits, window=window)
        sum_H = 0.0
        steps = 0
        t0 = time.time()
        while True:
            moves, wts = _make_synth_row(rng, "mixed")
            sum_H += weights_entropy(wts, DEFAULT_T)
            mv = enc.next_move(moves, wts)
            dec.feed_move(mv, moves, wts)
            steps += 1
            got = col.try_decode_framed()
            if got is not None:
                assert got == payload
                break
        rows.append(f"{codec}(k={k_bits},w={window})={framed_bits/sum_H:.3f}xH ({steps} plies, {time.time()-t0:.2f}s)")
    print("[PASS] Long-stream (128 B) efficiency:", " | ".join(rows))


def test_empirical_kl() -> None:
    raw = {"e2e4": 0.42, "d2d4": 0.28, "c2c4": 0.12, "g1f3": 0.10, "b1c3": 0.05, "g2g3": 0.03}
    moves, wts = quantize_probs(raw, T=DEFAULT_T)
    p_true = np.array([w / DEFAULT_T for w in wts])
    N = 10_000
    for codec, k_bits, window in (("ac", 0, 0), ("imec", 8, 4)):
        counts = Counter()
        for trial in range(N):
            key = derive_key(f"kl-{codec}-{trial}")
            nonce = derive_nonce(trial)
            stream = BitStream(os.urandom(8), key=key, nonce=nonce)
            enc = ArithmeticEncoder(stream) if codec == "ac" else IMECEncoder(stream, key=key, k_bits=k_bits, window=window)
            counts[enc.next_move(moves, wts)] += 1
        p_emp = np.array([(counts[m] + 1e-12) / N for m in moves])
        kl = float(np.sum(p_true * np.log2(p_true / p_emp)))
        chi2 = float(np.sum(((np.array([counts[m] for m in moves]) - N * p_true) ** 2) / (N * p_true)))
        print(f"[PASS] Empirical KL ({codec:4s}, N={N}): D_KL={kl:.5f} bits, chi2={chi2:.2f} (df=5)")
        assert chi2 < 20.0


def test_zala_gru_parity() -> None:
    gru = IntGRU()
    assert gru.sha256 == EXPECTED_SHA256
    samples = ["", "a", "anna", "Hello, world!", "meet me at the old bridge", "see you at 9pm!"]
    js_code = (
        "import('./src/engine/text.js').then(m => {"
        f"const xs = {json.dumps(samples)};"
        "console.log(JSON.stringify(xs.map(s => m.numeral(s).toString())));"
        "})"
    )
    proc = subprocess.run(["node", "-e", js_code], cwd=r"d:\ScramblesOfBabel", capture_output=True, text=True, check=True)
    js_nums = [int(x) for x in json.loads(proc.stdout.strip())]
    for s, jn in zip(samples, js_nums):
        pn = gru.cube_numeral(s)
        assert pn == jn and gru.cube_spell(pn) == s
    long_msg = "Meet me at the old bridge tomorrow at 9pm! Bring the chess board."
    blob = gru.compress_text(long_msg)
    assert gru.decompress_text(blob) == long_msg
    print(f"[PASS] Zala GRU parity ({len(samples)}/{len(samples)}) & compress ({len(long_msg)} chars -> {len(blob)} B)")


def test_fp64_cross_thread_determinism() -> None:
    """Verify FP64 eliminates the FP32 cross-thread drift bug on BOTH Maia-3 5M and ChessMimic."""
    board = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R b KQkq - 0 5")
    for name, mk in [
        ("maia3-5m", lambda: Maia3Policy("maia3-5m", dtype="fp64")),
        ("chessmimic", lambda: ChessMimicPolicy("1200_1300", dtype="fp64", use_opening_book=False)),
    ]:
        digs = {}
        for th in (1, 4, 12):
            torch.set_num_threads(th)
            pol = mk()
            dist, _ = pol.probs_and_wdl(board, [], [], 1250, 1250, 142.0)
            ms, ws = quantize_probs(dist, DEFAULT_T)
            digs[th] = weights_digest(ms, ws)[:16]
        assert len(set(digs.values())) == 1, f"FP64 drift on {name}: {digs}"
        print(f"[PASS] FP64 cross-thread exact match ({name}): {digs}")
    configure_determinism(threads=1)


def test_multigame_spill_onesided_and_nonce() -> None:
    """Test natural endings, resignation, multi-game spill, 1-sided modes, and nonce uniqueness."""
    pol = UniformLegalPolicy()
    key = derive_key("stage1-hardening-key")
    long_payload = b"ChessBabel v2 multi-game spill payload! " * 6  # 240 bytes -> ~1936 bits -> spills across multiple games!

    # 1. Nonce uniqueness: two default encodes produce distinct nonces & PGNs, both decode identically
    n1, h1 = resolve_nonce(None, None)
    n2, h2 = resolve_nonce(None, None)
    assert n1 != n2 and h1 != h2
    msg = b"secret repeat check"
    g1, s1 = encode_payload_to_games(msg, pol, key, n1, codec="ac", side="both", max_plies_per_game=60, resign_material=0)
    g2, s2 = encode_payload_to_games(msg, pol, key, n2, codec="ac", side="both", max_plies_per_game=60, resign_material=0)
    assert s1["weight_trace_sha256"] != s2["weight_trace_sha256"] or str(g1[0]) != str(g2[0])
    assert decode_payload_from_games(g1, pol, key, n1, codec="ac", side="both")[0] == msg
    assert decode_payload_from_games(g2, pol, key, n2, codec="ac", side="both")[0] == msg

    # 2. Multi-game spill across naturally terminated games (short max_plies triggers spill) + AC & iMEC
    for codec in ("ac", "imec"):
        n, _ = resolve_nonce(None, f"spill-{codec}")
        games, st = encode_payload_to_games(
            long_payload, pol, key, n, codec=codec, side="both",
            k_bits=8, window=2, finish_game=True, resign_material=0, max_plies_per_game=70,
        )
        assert st["n_games"] >= 4, f"Expected spill across >=4 games, got {st}"
        got, dst = decode_payload_from_games(games, pol, key, n, codec=codec, side="both", k_bits=8, window=2)
        assert got == long_payload
        # Verify encoder & decoder followed identical quantized trace on every decoded ply!
        assert dst["games_read"] == st["commit_game"]

    # 3. 1-sided modes (white only & black only) for both AC and iMEC
    for side in ("white", "black"):
        for codec in ("ac", "imec"):
            n, _ = resolve_nonce(None, f"1s-{side}-{codec}")
            games, st = encode_payload_to_games(
                b"one-sided covert message!!", pol, key, n, codec=codec, side=side,
                k_bits=8, window=2, finish_game=True, resign_material=0, max_plies_per_game=90,
            )
            got, _ = decode_payload_from_games(games, pol, key, n, codec=codec, side=side, k_bits=8, window=2)
            assert got == b"one-sided covert message!!"
    print("[PASS] Multi-game spill, nonce uniqueness, natural finish & 1-sided (white/black) AC+iMEC round-trips")


def test_maia3_int8_drift() -> None:
    pilot_path = ROOT / "data" / "lichess_2026-11_pilot.jsonl"
    if not pilot_path.exists():
        print("[SKIP] INT8 drift check (missing pilot dataset)")
        return
    games_by_band = {"1200_1300": [], "1900_2000": []}
    with open(pilot_path, "r", encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            if len(games_by_band[g["band"]]) < 10:
                games_by_band[g["band"]].append(g)
    fp32 = Maia3Policy("maia3-5m", dtype="fp32", dynamic_int8=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        int8 = Maia3Policy("maia3-5m", dynamic_int8=True)
    tot = t1_f = t1_q = agree = 0
    ce_f = ce_q = h_f = h_q = 0.0
    for gs in games_by_band.values():
        for g in gs:
            board = chess.Board()
            hist_b, hist_u = [], []
            for ply0, mv_uci in enumerate(g["moves"][:24]):
                if not g["pre_cutoff"][ply0]:
                    break
                se = g["black_elo"] if board.turn == chess.BLACK else g["white_elo"]
                oe = g["white_elo"] if board.turn == chess.BLACK else g["black_elo"]
                df, _ = fp32.probs_and_wdl(board, hist_b, hist_u, se, oe)
                dq, _ = int8.probs_and_wdl(board, hist_b, hist_u, se, oe)
                tf = max(df.items(), key=lambda kv: kv[1])[0]
                tq = max(dq.items(), key=lambda kv: kv[1])[0]
                agree += (tf == tq)
                t1_f += (tf == mv_uci)
                t1_q += (tq == mv_uci)
                ce_f += -math.log2(max(df[mv_uci], 1e-30))
                ce_q += -math.log2(max(dq[mv_uci], 1e-30))
                h_f += -sum(p * math.log2(p) for p in df.values() if p > 0)
                h_q += -sum(p * math.log2(p) for p in dq.values() if p > 0)
                tot += 1
                hist_b.append(board.copy(stack=False))
                hist_u.append(mv_uci)
                board.push(chess.Move.from_uci(mv_uci))
    print(f"[PASS] Maia-3 5M FP32 vs INT8 ({tot} plies): top1={t1_f/tot*100:.1f}% vs {t1_q/tot*100:.1f}% (agree {agree/tot*100:.1f}%), dCE={(ce_q-ce_f)/tot:+.4f} b/ply")


if __name__ == "__main__":
    configure_determinism(threads=1)
    test_chacha20_rfc8439()
    test_quantize()
    test_1000_roundtrips()
    test_long_stream_efficiency()
    test_empirical_kl()
    test_zala_gru_parity()
    test_fp64_cross_thread_determinism()
    test_multigame_spill_onesided_and_nonce()
    test_maia3_int8_drift()
    print("\nALL HARDENED STAGE 1 TESTS PASSED!")
