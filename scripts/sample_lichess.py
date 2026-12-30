"""Stream leak-free Lichess rated Blitz games into exact Elo-band JSONL files.

Both Maia-3 (trained 2023-01..2025-07) and ChessMimic (trained 2024-09..2025-08,
val 2025-09, test 2026-04) are strictly before 2026-05, so the default archive is
2026-11 (completely unseen by both models).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import chess
import chess.pgn
import zstandard as zstd

CLK_RE = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")
TC_RE = re.compile(r"^(\d+)\+(\d+)$")


def parse_clk(comment: str) -> float | None:
    m = CLK_RE.search(comment)
    if not m:
        return None
    h, mi, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return h * 3600.0 + mi * 60.0 + s


def parse_band(spec: str) -> tuple[str, int, int]:
    """Parse '1200-1299' -> ('1200_1300', 1200, 1299) or 'name:lo-hi'."""
    if ":" in spec:
        name, rng = spec.split(":", 1)
    else:
        rng = spec
        name = None
    lo_s, hi_s = rng.split("-", 1)
    lo, hi = int(lo_s), int(hi_s)
    if name is None:
        name = f"{lo}_{hi + 1}"
    return name, lo, hi


def game_stream_from_url(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "ChessBabel-Stage0/0.1 (offline academic research)"})
    resp = urllib.request.urlopen(req, timeout=60)
    dctx = zstd.ZstdDecompressor()
    reader = dctx.stream_reader(resp, read_across_frames=True)
    text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace", newline="\n")
    return resp, text


def game_stream_from_file(path: Path):
    f = open(path, "rb")
    dctx = zstd.ZstdDecompressor()
    reader = dctx.stream_reader(f, read_across_frames=True)
    text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace", newline="\n")
    return f, text


def extract_record(game: chess.pgn.Game, band_name: str, min_plies: int, clock_cutoff: float) -> tuple[dict | None, str | None]:
    h = game.headers
    if h.get("WhiteTitle") == "BOT" or h.get("BlackTitle") == "BOT":
        return None, "bot"
    variant = h.get("Variant", "Standard")
    if variant != "Standard":
        return None, "variant"
    if h.get("SetUp") == "1" or "FEN" in h:
        return None, "custom_fen"
    term = h.get("Termination", "")
    if term not in ("Normal", "Time forfeit"):
        return None, "termination"
    tc = h.get("TimeControl", "")
    m_tc = TC_RE.match(tc)
    if not m_tc:
        return None, "bad_tc"
    base_sec, inc_sec = float(m_tc.group(1)), float(m_tc.group(2))

    moves_uci: list[str] = []
    clocks_before: list[float] = []
    clocks_after: list[float] = []
    pre_cutoff_flags: list[bool] = []

    # Track each side's clock before making a move.
    clk_rem = [base_sec, base_sec]  # index 0 = White, 1 = Black
    board = game.board()
    node = game
    while node.variations:
        next_node = node.variation(0)
        mv = next_node.move
        if mv not in board.legal_moves:
            return None, "illegal_move"
        side_idx = 0 if board.turn == chess.WHITE else 1
        c_after = parse_clk(next_node.comment or "")
        if c_after is None:
            return None, "missing_clk"
        c_before = clk_rem[side_idx]
        both_ge_cutoff = (clk_rem[0] >= clock_cutoff) and (clk_rem[1] >= clock_cutoff)

        moves_uci.append(mv.uci())
        clocks_before.append(round(c_before, 2))
        clocks_after.append(round(c_after, 2))
        pre_cutoff_flags.append(both_ge_cutoff)

        clk_rem[side_idx] = c_after
        board.push(mv)
        node = next_node

    if len(moves_uci) < min_plies:
        return None, "too_short"

    # Extract lichess game id from Site header when available
    site = h.get("Site", "")
    game_id = site.rstrip("/").split("/")[-1] if site else ""

    return {
        "game_id": game_id,
        "band": band_name,
        "white_elo": int(h["WhiteElo"]),
        "black_elo": int(h["BlackElo"]),
        "time_control": tc,
        "base_sec": base_sec,
        "inc_sec": inc_sec,
        "result": h.get("Result", "*"),
        "termination": term,
        "utc_date": h.get("UTCDate", ""),
        "utc_time": h.get("UTCTime", ""),
        "eco": h.get("ECO", ""),
        "total_plies": len(moves_uci),
        "pre_cutoff_plies": sum(pre_cutoff_flags),
        "moves": moves_uci,
        "clocks_before": clocks_before,
        "clocks_after": clocks_after,
        "pre_cutoff": pre_cutoff_flags,
    }, None


def main() -> int:
    ap = argparse.ArgumentParser(description="Stream leak-free Lichess Blitz games into JSONL.")
    ap.add_argument("--month", default="2026-11", help="Lichess archive month YYYY-MM (must be >= 2026-05)")
    ap.add_argument("--input", type=Path, default=None, help="Optional local .pgn.zst instead of streaming URL")
    ap.add_argument("--bands", nargs="+", default=["1200_1300:1200-1299", "1900_2000:1900-1999"])
    ap.add_argument("--per-band", type=int, default=500)
    ap.add_argument("--min-plies", type=int, default=20)
    ap.add_argument("--clock-cutoff", type=float, default=30.0)
    ap.add_argument("--stride", type=int, default=1, help="Keep 1 in N matching games to spread across time")
    ap.add_argument("--max-scanned", type=int, default=2_000_000)
    ap.add_argument("--out", type=Path, default=Path("data/lichess_2026-11_pilot.jsonl"))
    args = ap.parse_args()

    bands = [parse_band(b) for b in args.bands]
    counts = {name: 0 for name, _, _ in bands}
    match_seen = {name: 0 for name, _, _ in bands}
    skips: dict[str, int] = {}
    scanned = 0
    utc_min = None
    utc_max = None

    url = f"https://database.lichess.org/standard/lichess_db_standard_rated_{args.month}.pgn.zst"
    source = str(args.input) if args.input else url
    print(f"Streaming from: {source}", flush=True)
    print(f"Target: {args.per_band} games/band for {bands}, min_plies={args.min_plies}, clk>={args.clock_cutoff}s, stride={args.stride}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw_handle, text_stream = game_stream_from_file(args.input) if args.input else game_stream_from_url(url)
    t0 = time.time()
    last_log = t0

    try:
        with open(args.out, "w", encoding="utf-8") as fout:
            while scanned < args.max_scanned:
                game = chess.pgn.read_game(text_stream)
                if game is None:
                    break
                scanned += 1
                h = game.headers
                if "Rated Blitz game" not in h.get("Event", ""):
                    skips["not_blitz"] = skips.get("not_blitz", 0) + 1
                    continue
                try:
                    we = int(h.get("WhiteElo", -1))
                    be = int(h.get("BlackElo", -1))
                except ValueError:
                    skips["bad_elo"] = skips.get("bad_elo", 0) + 1
                    continue

                matched_band = None
                for name, lo, hi in bands:
                    if counts[name] < args.per_band and lo <= we <= hi and lo <= be <= hi:
                        matched_band = name
                        break
                if matched_band is None:
                    continue

                match_seen[matched_band] += 1
                if args.stride > 1 and (match_seen[matched_band] - 1) % args.stride != 0:
                    continue

                rec, err = extract_record(game, matched_band, args.min_plies, args.clock_cutoff)
                if err is not None:
                    skips[err] = skips.get(err, 0) + 1
                    continue

                fout.write(json.dumps(rec, separators=(",", ":")) + "\n")
                counts[matched_band] += 1
                stamp = f"{rec['utc_date']}T{rec['utc_time']}"
                if utc_min is None or stamp < utc_min:
                    utc_min = stamp
                if utc_max is None or stamp > utc_max:
                    utc_max = stamp

                now = time.time()
                if now - last_log >= 5.0:
                    print(f"  [{now - t0:6.1f}s] scanned={scanned:,} collected={counts}", flush=True)
                    last_log = now

                if all(c >= args.per_band for c in counts.values()):
                    break
    finally:
        text_stream.close()
        raw_handle.close()

    elapsed = time.time() - t0
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    meta = {
        "source": source,
        "month": args.month,
        "bands": [{"name": n, "lo": lo, "hi": hi} for n, lo, hi in bands],
        "per_band_target": args.per_band,
        "collected": counts,
        "scanned_games": scanned,
        "skips": skips,
        "min_plies": args.min_plies,
        "clock_cutoff_sec": args.clock_cutoff,
        "stride": args.stride,
        "utc_min": utc_min,
        "utc_max": utc_max,
        "elapsed_sec": round(elapsed, 2),
        "output": str(args.out),
        "sha256": sha,
    }
    meta_path = args.out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {elapsed:.1f}s: collected={counts}, scanned={scanned:,}, sha256={sha[:16]}...", flush=True)
    print(f"Meta written to: {meta_path}", flush=True)
    return 0 if all(c >= args.per_band for c in counts.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
