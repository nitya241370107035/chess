"""ChessBabel v2 CLI: hardened deterministic chess move-trajectory steganography.

Stage 1 hardening fixes included:
- Public 96-bit ChaCha20 nonce per message (random by default, or derived from
  --msg-id), stored in PGN [MsgNonce] header so keys are never nonce-reused.
- Natural game termination (--finish-game ON by default): keeps playing
  ChaCha20-padded moves until checkmate/draw/resignation, spilling longer
  messages cleanly across multiple games.
- True 1-sided mode (--side white|black) alongside 2-sided (--side both):
  only the chosen side's moves carry message bits; opponent moves are skipped
  during decoding.
- Entropy-coupled realistic blitz [%clk] annotations written to PGN and read
  back identically on decode so ChessMimic stays perfectly synchronized.
- Canonical deterministic IEEE-754 FP64 runtime (torch threads=1, deterministic
  algorithms on) to prevent the FP32 cross-thread drift caught in Stage 1 audit.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import sys
from pathlib import Path

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cipher import BitCollector, BitStream, derive_key, derive_nonce, prf_u64  # noqa: E402
from policies import ChessMimicPolicy, Maia3Policy, UniformLegalPolicy, configure_determinism  # noqa: E402
from quantize import DEFAULT_T, quantize_probs, weights_entropy  # noqa: E402
from stego_codecs import ArithmeticDecoder, ArithmeticEncoder, IMECDecoder, IMECEncoder  # noqa: E402

CLK_RE = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")
PIECE_VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def format_clk(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}"


def parse_clk(comment: str) -> float | None:
    m = CLK_RE.search(comment or "")
    if not m:
        return None
    return int(m.group(1)) * 3600.0 + int(m.group(2)) * 60.0 + float(m.group(3))


def material_deficit(board: chess.Board) -> int:
    """Material deficit from side-to-move's perspective (positive = down material)."""
    stm = board.turn
    ours = sum(len(board.pieces(pt, stm)) * val for pt, val in PIECE_VAL.items())
    theirs = sum(len(board.pieces(pt, not stm)) * val for pt, val in PIECE_VAL.items())
    return theirs - ours


def should_resign(
    board: chess.Board,
    ply: int,
    wdl: tuple[float, float, float] | None,
    lost_streak: int,
    resign_loss_prob: float,
    resign_material: int,
    resign_min_ply: int,
    resign_streak: int,
    resign_prob: float,
    rng_key: bytes,
    game_idx: int,
) -> tuple[bool, int]:
    """Check if side-to-move realistically resigns (never affects decoder sync!)."""
    if ply < resign_min_ply:
        return False, 0
    is_lost = False
    if wdl is not None:
        win, draw, loss = wdl
        is_lost = (loss >= resign_loss_prob and win <= 0.04)
    elif resign_material > 0:
        is_lost = material_deficit(board) >= resign_material
    if not is_lost:
        return False, 0
    streak = lost_streak + 1
    if streak < resign_streak:
        return False, streak
    # Probabilistic resignation avoids a hard deterministic trigger ply
    r = prf_u64(rng_key, f"resign:{game_idx}:{ply}".encode("ascii")) / (1 << 64)
    return (r < resign_prob), streak


def simulate_think_time(
    clk_rem: float,
    inc_sec: float,
    ply: int,
    H_bits: float,
    rng_key: bytes,
    game_idx: int,
) -> float:
    """Independent blitz think-time heuristic (stored in PGN [%clk] for exact decode)."""
    if clk_rem <= 5.0:
        return max(0.5, min(clk_rem, 1.0))
    u = prf_u64(rng_key, f"clk:{game_idx}:{ply}".encode("ascii")) / (1 << 64)
    # Faster in early opening, slower on high-entropy middlegame decisions
    base_mean = 1.2 if ply < 8 else (0.9 + 1.4 * max(0.0, H_bits))
    spend = base_mean * (0.4 + 1.3 * u)
    # Never blow more than 12% of remaining clock in one move
    spend = min(spend, max(0.5, clk_rem * 0.12))
    return max(1.0, clk_rem - spend + inc_sec)


def sample_independent_move(moves: list[str], weights: list[int], key: bytes, tag: str) -> str:
    """Sample an opponent move from quantized prior independently of the stego message."""
    T = sum(weights)
    target = (prf_u64(key, tag.encode("ascii")) * T) >> 64
    acc = 0
    for m, w in zip(moves, weights):
        acc += w
        if target < acc and w > 0:
            return m
    for m, w in zip(reversed(moves), reversed(weights)):
        if w > 0:
            return m
    return moves[0]


def side_controls(side_mode: str, turn: chess.Color) -> bool:
    if side_mode == "both":
        return True
    if side_mode == "white":
        return turn == chess.WHITE
    if side_mode == "black":
        return turn == chess.BLACK
    raise ValueError(f"Invalid side mode: {side_mode}")


def resolve_nonce(nonce_hex: str | None, msg_id: str | None) -> tuple[bytes, str]:
    if nonce_hex is not None:
        raw = bytes.fromhex(nonce_hex)
        if len(raw) != 12:
            raise ValueError("--nonce must be exactly 24 hex chars (12 bytes)")
        return raw, raw.hex()
    if msg_id is not None:
        raw = hashlib.sha256(b"CB-msgid|" + msg_id.encode("utf-8")).digest()[:12]
        return raw, raw.hex()
    raw = os.urandom(12)
    return raw, raw.hex()


def build_policy(args):
    dtype = getattr(args, "dtype", "fp64")
    if args.model == "uniform":
        return UniformLegalPolicy()
    if args.model.startswith("maia3-"):
        return Maia3Policy(
            alias=args.model,
            device=args.device,
            dtype=dtype,
            use_opening_book=args.book,
            book_band=args.band,
            book_max_ply=args.book_max_ply,
            dynamic_int8=args.int8,
        )
    if args.model == "chessmimic":
        return ChessMimicPolicy(
            band=args.band,
            device=args.device,
            dtype=dtype,
            use_opening_book=args.book,
            book_max_ply=args.book_max_ply,
        )
    raise ValueError(f"Unknown model: {args.model}")


def make_encoder(codec: str, stream: BitStream, key: bytes, k_bits: int, window: int):
    if codec == "ac":
        return ArithmeticEncoder(stream)
    if codec == "imec":
        return IMECEncoder(stream, key=key, k_bits=k_bits, window=window)
    raise ValueError(f"Unknown codec: {codec}")


def make_decoder(codec: str, collector: BitCollector, k_bits: int, window: int):
    if codec == "ac":
        return ArithmeticDecoder(collector)
    if codec == "imec":
        return IMECDecoder(collector, k_bits=k_bits, window=window)
    raise ValueError(f"Unknown codec: {codec}")


def encode_payload_to_games(
    payload: bytes,
    policy,
    key: bytes,
    nonce: bytes,
    codec: str = "ac",
    elo: int = 1250,
    side: str = "both",
    k_bits: int = 8,
    window: int = 4,
    T: int = DEFAULT_T,
    allow_zero: bool = True,
    finish_game: bool = True,
    resign_loss_prob: float = 0.96,
    resign_material: int = 11,
    resign_min_ply: int = 24,
    resign_streak: int = 4,
    resign_prob: float = 0.35,
    max_plies_per_game: int = 180,
    max_games: int = 50,
    base_sec: float = 180.0,
    inc_sec: float = 2.0,
    runtime_tag: str = "",
) -> tuple[list[chess.pgn.Game], dict]:
    """Encode payload bytes into 1+ naturally terminated PGN games with ChaCha20 padding."""
    framed_bits = (len(payload) + 2) * 8
    games: list[chess.pgn.Game] = []
    stream = BitStream(payload, key=key, nonce=nonce)
    enc = make_encoder(codec, stream, key=key, k_bits=k_bits, window=window)
    ver_col = BitCollector(key=key, nonce=nonce)
    ver_dec = make_decoder(codec, ver_col, k_bits=k_bits, window=window)

    # Independent PRF subkey for opponent simulation, clocks, and resignation (never leaks payload)
    sim_key = hashlib.sha256(key + b"|sim|" + nonce).digest()
    total_plies = 0
    stego_plies = 0
    total_H_stego = 0.0
    row_hashes = hashlib.sha256()
    msg_committed = False
    commit_game = None
    commit_ply = None
    terminations: list[str] = []

    while not msg_committed:
        gi = len(games)
        if gi >= max_games:
            raise RuntimeError(f"Payload did not commit within max_games={max_games}")
        board = chess.Board()
        hist_boards: list[chess.Board] = []
        hist_uci: list[str] = []
        clk_rem = [base_sec, base_sec]  # [White, Black]
        lost_streak = [0, 0]

        game = chess.pgn.Game()
        game.headers["Event"] = "ChessBabel v2 Offline Research"
        game.headers["Site"] = "local"
        game.headers["Round"] = str(gi + 1)
        game.headers["White"] = policy.name if side_controls(side, chess.WHITE) else f"sim_{policy.name}"
        game.headers["Black"] = policy.name if side_controls(side, chess.BLACK) else f"sim_{policy.name}"
        game.headers["WhiteElo"] = str(elo)
        game.headers["BlackElo"] = str(elo)
        game.headers["TimeControl"] = f"{int(base_sec)}+{int(inc_sec)}"
        game.headers["Codec"] = codec + (f"(k={k_bits},w={window})" if codec == "imec" else "")
        game.headers["Side"] = side
        game.headers["QuantT"] = str(T)
        game.headers["Precision"] = policy.dtype
        game.headers["MsgNonce"] = nonce.hex()
        if runtime_tag:
            game.headers["EngineRuntime"] = runtime_tag
        node = game

        ply = 0
        end_reason = "max_plies"
        result_str = "*"
        while not board.is_game_over(claim_draw=True) and ply < max_plies_per_game:
            side_idx = 0 if board.turn == chess.WHITE else 1
            clk_before = clk_rem[side_idx]
            dist, wdl = policy.probs_and_wdl(board, hist_boards, hist_uci, elo, elo, clock_sec=clk_before)

            # Realistic resignation (only after msg? No! MUST happen naturally even mid-message,
            # spilling remaining bits into the next game so game lengths stay realistic!)
            if resign_loss_prob < 1.0 or resign_material > 0:
                resign_now, lost_streak[side_idx] = should_resign(
                    board, ply, wdl, lost_streak[side_idx],
                    resign_loss_prob, resign_material, resign_min_ply, resign_streak, resign_prob,
                    sim_key, gi,
                )
                if resign_now:
                    end_reason = "resign"
                    result_str = "0-1" if board.turn == chess.WHITE else "1-0"
                    break

            moves, weights = quantize_probs(dist, T=T, allow_zero=allow_zero)
            H_here = weights_entropy(weights, T)
            is_stego = side_controls(side, board.turn)
            if is_stego:
                row_hashes.update(f"{gi}:{ply}:".encode("ascii"))
                for m, w in zip(moves, weights):
                    row_hashes.update(f"{m}={w},".encode("ascii"))
                mv_uci = enc.next_move(moves, weights)
                ver_dec.feed_move(mv_uci, moves, weights)
                total_H_stego += H_here
                stego_plies += 1
            else:
                mv_uci = sample_independent_move(moves, weights, sim_key, f"opp:{gi}:{ply}")

            clk_after = float(max(0, int(round(simulate_think_time(clk_before, inc_sec, ply, H_here, sim_key, gi)))))
            clk_rem[side_idx] = clk_after

            mv = chess.Move.from_uci(mv_uci)
            hist_boards.append(board.copy(stack=False))
            hist_uci.append(mv_uci)
            board.push(mv)
            node = node.add_variation(mv)
            node.comment = f"[%clk {format_clk(clk_after)}]"
            ply += 1
            total_plies += 1

            if not msg_committed and ver_col.try_decode_framed() is not None:
                msg_committed = True
                commit_game = gi + 1
                commit_ply = ply
                if not finish_game:
                    end_reason = "msg_committed_stop"
                    result_str = "*"
                    break

        if board.is_game_over(claim_draw=True):
            result_str = board.result(claim_draw=True)
            if board.is_checkmate():
                end_reason = "checkmate"
            elif board.is_stalemate():
                end_reason = "stalemate"
            elif board.is_insufficient_material():
                end_reason = "insufficient_material"
            else:
                end_reason = "draw_rule"

        game.headers["Result"] = result_str
        game.headers["Termination"] = "Normal" if end_reason in ("checkmate", "stalemate", "insufficient_material", "draw_rule", "resign") else "Unterminated"
        game.headers["EndReason"] = end_reason
        terminations.append(end_reason)
        games.append(game)

    stats = {
        "n_games": len(games),
        "commit_game": commit_game,
        "commit_ply": commit_ply,
        "terminations": terminations,
        "total_plies": total_plies,
        "stego_plies": stego_plies,
        "side": side,
        "payload_bytes": len(payload),
        "framed_bits": framed_bits,
        "nonce": nonce.hex(),
        "precision": policy.dtype,
        "mean_H_stego_bits_per_ply": round(total_H_stego / stego_plies, 4) if stego_plies else 0.0,
        "total_H_stego_bits": round(total_H_stego, 2),
        "weight_trace_sha256": row_hashes.hexdigest(),
    }
    return games, stats


def decode_payload_from_games(
    games: list[chess.pgn.Game],
    policy,
    key: bytes,
    nonce: bytes,
    codec: str = "ac",
    elo: int = 1250,
    side: str = "both",
    k_bits: int = 8,
    window: int = 4,
    T: int = DEFAULT_T,
    allow_zero: bool = True,
    base_sec: float = 180.0,
) -> tuple[bytes, dict]:
    col = BitCollector(key=key, nonce=nonce)
    dec = make_decoder(codec, col, k_bits=k_bits, window=window)
    row_hashes = hashlib.sha256()
    total_plies = 0
    stego_plies = 0

    for gi, game in enumerate(games):
        tc = game.headers.get("TimeControl", "")
        bsec = float(tc.split("+")[0]) if "+" in tc and tc.split("+")[0].isdigit() else base_sec
        clk_rem = [bsec, bsec]
        board = chess.Board()
        hist_boards: list[chess.Board] = []
        hist_uci: list[str] = []
        node = game
        ply = 0
        while node.variations:
            next_node = node.variation(0)
            mv = next_node.move
            side_idx = 0 if board.turn == chess.WHITE else 1
            clk_before = clk_rem[side_idx]
            mv_uci = mv.uci()

            if side_controls(side, board.turn):
                dist, _ = policy.probs_and_wdl(board, hist_boards, hist_uci, elo, elo, clock_sec=clk_before)
                moves, weights = quantize_probs(dist, T=T, allow_zero=allow_zero)
                row_hashes.update(f"{gi}:{ply}:".encode("ascii"))
                for m, w in zip(moves, weights):
                    row_hashes.update(f"{m}={w},".encode("ascii"))
                dec.feed_move(mv_uci, moves, weights)
                stego_plies += 1

            c_after = parse_clk(next_node.comment)
            if c_after is not None:
                clk_rem[side_idx] = c_after
            hist_boards.append(board.copy(stack=False))
            hist_uci.append(mv_uci)
            board.push(mv)
            node = next_node
            ply += 1
            total_plies += 1

            payload = col.try_decode_framed()
            if payload is not None:
                return payload, {
                    "games_read": gi + 1,
                    "plies_read": total_plies,
                    "stego_plies_read": stego_plies,
                    "weight_trace_sha256": row_hashes.hexdigest(),
                }

    dec.finalize()
    payload = col.try_decode_framed()
    if payload is None:
        raise ValueError(f"Insufficient plies to recover full payload (collected {col.num_bytes} bytes)")
    return payload, {
        "games_read": len(games),
        "plies_read": total_plies,
        "stego_plies_read": stego_plies,
        "weight_trace_sha256": row_hashes.hexdigest(),
    }


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default="maia3-5m", help="uniform | maia3-5m | maia3-23m | chessmimic")
    p.add_argument("--band", default="1200_1300", help="ChessMimic / opening-book Elo band")
    p.add_argument("--elo", type=int, default=1250)
    p.add_argument("--side", choices=["both", "white", "black"], default="both")
    p.add_argument("--book", action="store_true", help="Overlay empirical opening book (plies 1..book-max-ply)")
    p.add_argument("--book-max-ply", type=int, default=10)
    p.add_argument("--dtype", choices=["fp64", "fp32"], default="fp64", help="fp64 eliminates FP32 cross-thread drift")
    p.add_argument("--int8", action="store_true", help="Dynamic INT8 quantization for Maia-3")
    p.add_argument("--codec", choices=["ac", "imec"], default="ac")
    p.add_argument("--k-bits", type=int, default=8)
    p.add_argument("--window", type=int, default=4)
    p.add_argument("--T", type=int, default=DEFAULT_T)
    p.add_argument("--key", required=True)
    p.add_argument("--nonce", default=None, help="Explicit 24-hex-char (96-bit) public ChaCha20 nonce")
    p.add_argument("--msg-id", default=None, help="Deterministic message ID used to derive 96-bit nonce")
    p.add_argument("--gru", action="store_true", help="Compress/decompress printable ASCII with Zala's gru.sbn")
    p.add_argument("--device", default="cpu")


def main() -> int:
    ap = argparse.ArgumentParser(description="ChessBabel v2 deterministic steganography CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_enc = sub.add_parser("encode")
    p_enc.add_argument("--text", required=True)
    p_enc.add_argument("--out", type=Path, required=True)
    p_enc.add_argument("--no-finish-game", action="store_true", help="Stop immediately when message commits (debug only)")
    p_enc.add_argument("--resign-loss-prob", type=float, default=0.96)
    p_enc.add_argument("--resign-material", type=int, default=11)
    p_enc.add_argument("--resign-min-ply", type=int, default=24)
    p_enc.add_argument("--resign-streak", type=int, default=4)
    p_enc.add_argument("--resign-prob", type=float, default=0.35)
    p_enc.add_argument("--max-plies", type=int, default=180)
    _add_common_args(p_enc)

    p_dec = sub.add_parser("decode")
    p_dec.add_argument("--pgn", type=Path, required=True)
    _add_common_args(p_dec)

    args = ap.parse_args()
    runtime_tag = configure_determinism(threads=1)
    key = derive_key(args.key)
    policy = build_policy(args)

    if args.cmd == "encode":
        nonce, nonce_hex = resolve_nonce(args.nonce, args.msg_id)
        if args.gru:
            from zala_gru import IntGRU
            gru = IntGRU()
            payload = gru.compress_text(args.text)
            print(f"GRU compressed {len(args.text)} chars -> {len(payload)} bytes ({gru.ideal_bits(args.text):.2f} ideal bits)")
        else:
            payload = args.text.encode("utf-8")
        games, stats = encode_payload_to_games(
            payload, policy, key, nonce,
            codec=args.codec, elo=args.elo, side=args.side,
            k_bits=args.k_bits, window=args.window, T=args.T,
            finish_game=not args.no_finish_game,
            resign_loss_prob=args.resign_loss_prob,
            resign_material=args.resign_material,
            resign_min_ply=args.resign_min_ply,
            resign_streak=args.resign_streak,
            resign_prob=args.resign_prob,
            max_plies_per_game=args.max_plies,
            runtime_tag=runtime_tag,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n\n".join(str(g) for g in games) + "\n", encoding="utf-8")
        print(f"Wrote {len(games)} game(s) (nonce={nonce_hex}) -> {args.out}")
        print(json.dumps(stats, indent=2))
        return 0

    raw_pgn = args.pgn.read_text(encoding="utf-8")
    games: list[chess.pgn.Game] = []
    bio = io.StringIO(raw_pgn)
    while True:
        g = chess.pgn.read_game(bio)
        if g is None:
            break
        games.append(g)
    if not games:
        raise ValueError("No games found in PGN")
    hdr = games[0].headers
    # Read public nonce from PGN header when not supplied on CLI
    hdr_nonce = hdr.get("MsgNonce")
    nonce, _ = resolve_nonce(args.nonce or hdr_nonce, args.msg_id)
    if "QuantT" in hdr and int(hdr["QuantT"]) != args.T:
        raise ValueError(f"PGN QuantT={hdr['QuantT']} != --T={args.T}")
    if "Side" in hdr and hdr["Side"] != args.side:
        raise ValueError(f"PGN Side={hdr['Side']} != --side={args.side}")
    if "Precision" in hdr and hdr["Precision"] != policy.dtype:
        print(f"WARNING: PGN Precision={hdr['Precision']} vs decoder Precision={policy.dtype}", file=sys.stderr)

    payload, stats = decode_payload_from_games(
        games, policy, key, nonce,
        codec=args.codec, elo=args.elo, side=args.side,
        k_bits=args.k_bits, window=args.window, T=args.T,
    )
    if args.gru:
        from zala_gru import IntGRU
        text = IntGRU().decompress_text(payload)
    else:
        text = payload.decode("utf-8")
    print(f"Decoded ({stats['games_read']} game(s), {stats['plies_read']} plies): {text!r}")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
