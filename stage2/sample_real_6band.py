"""Stage 2 leak-free 6-band Lichess Blitz human ground-truth sampler.

- Source: lichess_db_standard_rated_2026-11.pgn.zst (strictly after Maia-3 2025-07
  AND ChessMimic train 2025-08 / val 2025-09 / test 2026-04).
- Disjoint from Stage 0 pilot by skipping the first 170,000 scanned games.
- 6 exact ChessMimic-aligned 100-Elo bands:
    1100_1200, 1300_1400, 1500_1600, 1700_1800, 1900_2000, 2100_2200
- Strict filtering: Standard Rated Blitz, human vs human (no BOT titles),
  both players in the same band, valid [%clk] tags on every ply, Normal
  termination (excludes Time forfeit so termination matches non-flagging stego
  games; timeout counts logged transparently in meta.json), min_plies=20.
- Saves:
    data/stage2/real_human.jsonl
    data/stage2/real_meta.json
    data/stage2/real_stats.json  (per-band termination, lengths, TC mix, resign material)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import zstandard as zstd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eco import EcoTable  # noqa: E402

CLK_RE = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")
TC_RE = re.compile(r"^(\d+)\+(\d+)$")
PIECE_VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}

DEFAULT_BANDS = [
    ("1100_1200", 1100, 1199),
    ("1300_1400", 1300, 1399),
    ("1500_1600", 1500, 1599),
    ("1700_1800", 1700, 1799),
    ("1900_2000", 1900, 1999),
    ("2100_2200", 2100, 2199),
]


def parse_clk(comment: str) -> float | None:
    m = CLK_RE.search(comment or "")
    if not m:
        return None
    return int(m.group(1)) * 3600.0 + int(m.group(2)) * 60.0 + float(m.group(3))


def material_deficit(board: chess.Board) -> int:
    stm = board.turn
    ours = sum(len(board.pieces(pt, stm)) * val for pt, val in PIECE_VAL.items())
    theirs = sum(len(board.pieces(pt, not stm)) * val for pt, val in PIECE_VAL.items())
    return theirs - ours


def stream_url(url: str):
    """Stream via curl.exe on Windows for much faster buffered HTTP downloads."""
    proc = subprocess.Popen(
        ["curl.exe", "-sSL", "--fail", "--retry", "3", "-A", "ChessBabel-Stage2/0.1 (offline academic research)", url],
        stdout=subprocess.PIPE,
    )
    assert proc.stdout is not None
    dctx = zstd.ZstdDecompressor()
    reader = dctx.stream_reader(proc.stdout, read_across_frames=True)
    text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace", newline="\n")
    return proc, text


def extract_game(game: chess.pgn.Game, band: str, min_plies: int, clock_cutoff: float, eco_tbl: EcoTable) -> tuple[dict | None, str | None]:
    h = game.headers
    if h.get("WhiteTitle") == "BOT" or h.get("BlackTitle") == "BOT":
        return None, "bot"
    if h.get("Variant", "Standard") != "Standard":
        return None, "variant"
    if h.get("SetUp") == "1" or "FEN" in h:
        return None, "custom_fen"
    term_hdr = h.get("Termination", "")
    if term_hdr == "Time forfeit":
        return None, "timeout"
    if term_hdr != "Normal":
        return None, f"term_{term_hdr}"
    tc = h.get("TimeControl", "")
    mtc = TC_RE.match(tc)
    if not mtc:
        return None, "bad_tc"
    base_sec, inc_sec = float(mtc.group(1)), float(mtc.group(2))

    moves_uci: list[str] = []
    clocks_after: list[int] = []
    pre_30s = 0
    clk_rem = [base_sec, base_sec]
    board = game.board()
    node = game
    while node.variations:
        nxt = node.variation(0)
        mv = nxt.move
        if mv not in board.legal_moves:
            return None, "illegal"
        c_after = parse_clk(nxt.comment)
        if c_after is None:
            return None, "missing_clk"
        side_idx = 0 if board.turn == chess.WHITE else 1
        if clk_rem[0] >= clock_cutoff and clk_rem[1] >= clock_cutoff:
            pre_30s += 1
        moves_uci.append(mv.uci())
        clocks_after.append(int(round(c_after)))
        clk_rem[side_idx] = c_after
        board.push(mv)
        node = nxt

    if len(moves_uci) < min_plies:
        return None, "too_short"

    result = h.get("Result", "*")
    if board.is_checkmate():
        term_type = "checkmate"
    elif result == "1/2-1/2":
        term_type = "draw"
    elif result in ("1-0", "0-1"):
        term_type = "resign"
    else:
        return None, "unfinished"

    resign_deficit = None
    if term_type == "resign":
        loser_color = chess.WHITE if result == "0-1" else chess.BLACK
        ours = sum(len(board.pieces(pt, loser_color)) * v for pt, v in PIECE_VAL.items())
        theirs = sum(len(board.pieces(pt, not loser_color)) * v for pt, v in PIECE_VAL.items())
        resign_deficit = theirs - ours

    # Canonical SAN movetext (matches stego games format cleanly)
    exporter = chess.pgn.StringExporter(headers=False, variations=False, comments=False)
    clean_game = chess.pgn.Game()
    cnode = clean_game
    b2 = chess.Board()
    for u in moves_uci:
        mv = chess.Move.from_uci(u)
        cnode = cnode.add_variation(mv)
        b2.push(mv)
    clean_game.headers["Result"] = result
    pgn_moves = clean_game.accept(exporter).strip()

    eco = h.get("ECO", "") or eco_tbl.lookup_moves(moves_uci)[0]
    site = h.get("Site", "")
    game_id = site.rstrip("/").split("/")[-1] if site else ""

    return {
        "game_id": game_id,
        "source": "real_human",
        "elo_band": band,
        "white_elo": int(h["WhiteElo"]),
        "black_elo": int(h["BlackElo"]),
        "time_control": tc,
        "base_sec": base_sec,
        "inc_sec": inc_sec,
        "utc_date": h.get("UTCDate", ""),
        "utc_time": h.get("UTCTime", ""),
        "pgn_moves": pgn_moves,
        "moves_uci": moves_uci,
        "clocks_after": clocks_after,
        "total_plies": len(moves_uci),
        "pre_30s_plies": pre_30s,
        "termination_type": term_type,
        "resign_material_deficit": resign_deficit,
        "result": result,
        "opening_eco": eco,
        "raw_bits_embedded": 0,
        "bits_per_ply": 0.0,
        "H_bits_total": 0.0,
        "decode_verified": True,
        "seed": "",
        "nonce": "",
        "payload_sha256": "",
        "weight_trace_sha256": "",
    }, None


def compute_stats(records: list[dict]) -> dict:
    by_band: dict[str, list[dict]] = {}
    for r in records:
        by_band.setdefault(r["elo_band"], []).append(r)
    out = {}
    for b, rs in sorted(by_band.items()):
        n = len(rs)
        terms = Counter(r["termination_type"] for r in rs)
        tcs = Counter(r["time_control"] for r in rs)
        plies = np.array([r["total_plies"] for r in rs], dtype=np.float64)
        pre30 = np.array([r["pre_30s_plies"] for r in rs], dtype=np.float64)
        res_def = [r["resign_material_deficit"] for r in rs if r["resign_material_deficit"] is not None]
        res_plies = [r["total_plies"] for r in rs if r["termination_type"] == "resign"]
        out[b] = {
            "n_games": n,
            "term_frac": {k: round(terms.get(k, 0) / n, 4) for k in ("resign", "checkmate", "draw")},
            "term_counts": dict(terms),
            "mean_plies": round(float(plies.mean()), 2),
            "median_plies": float(np.median(plies)),
            "std_plies": round(float(plies.std(ddof=1)), 2) if n > 1 else 0.0,
            "p10_p90_plies": [float(np.percentile(plies, 10)), float(np.percentile(plies, 90))],
            "mean_pre30_plies": round(float(pre30.mean()), 2),
            "top_tcs": tcs.most_common(5),
            "resign_material_median": float(np.median(res_def)) if res_def else 0.0,
            "resign_material_p25_p75": [float(np.percentile(res_def, 25)), float(np.percentile(res_def, 75))] if res_def else [0.0, 0.0],
            "resign_ply_p10_med": [float(np.percentile(res_plies, 10)), float(np.median(res_plies))] if res_plies else [0.0, 0.0],
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 2 leak-free 6-band Lichess sampler.")
    ap.add_argument("--month", default="2026-11")
    ap.add_argument("--per-band", type=int, default=300)
    ap.add_argument("--skip-first", type=int, default=170_000, help="Skip Stage 0 games for zero overlap")
    ap.add_argument("--stride", type=int, default=10, help="Keep 1 in N matching games for time diversity")
    ap.add_argument("--band-strides", default="", help="Optional per-band overrides, e.g. 1100_1200=1,1700_1800=3,2100_2200=1")
    ap.add_argument("--append", action="store_true", help="Resume from existing --out JSONL, deduplicating by game_id")
    ap.add_argument("--min-plies", type=int, default=20)
    ap.add_argument("--clock-cutoff", type=float, default=30.0)
    ap.add_argument("--max-scanned", type=int, default=3_000_000)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "stage2" / "real_human.jsonl")
    args = ap.parse_args()

    band_strides = {name: max(1, args.stride) for name, _, _ in DEFAULT_BANDS}
    if args.band_strides.strip():
        for item in args.band_strides.split(","):
            item = item.strip()
            if not item:
                continue
            k, v = item.split("=", 1)
            band_strides[k.strip()] = max(1, int(v.strip()))

    eco_tbl = EcoTable()
    counts = {name: 0 for name, _, _ in DEFAULT_BANDS}
    seen_match = {name: 0 for name, _, _ in DEFAULT_BANDS}
    seen_ids: set[str] = set()
    skips: dict[str, int] = {}
    scanned = 0
    utc_min = utc_max = None
    records: list[dict] = []
    resumed_count = 0

    if args.append and args.out.exists():
        good_lines: list[str] = []
        bad_lines = 0
        for raw_line in args.out.read_text(encoding="utf-8", errors="replace").splitlines():
            s = raw_line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                bad_lines += 1
                continue
            gid = rec.get("game_id", "")
            b = rec.get("elo_band", "")
            if gid and gid in seen_ids:
                continue
            if b in counts:
                if gid:
                    seen_ids.add(gid)
                records.append(rec)
                good_lines.append(s)
                counts[b] += 1
                stamp = f"{rec.get('utc_date', '')}T{rec.get('utc_time', '')}"
                if stamp != "T":
                    if utc_min is None or stamp < utc_min:
                        utc_min = stamp
                    if utc_max is None or stamp > utc_max:
                        utc_max = stamp
        # Rewrite cleanly without any truncated trailing line
        tmp = args.out.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(good_lines) + ("\n" if good_lines else ""), encoding="utf-8")
        tmp.replace(args.out)
        resumed_count = len(records)
        print(f"Resumed {resumed_count} valid games (dropped {bad_lines} bad lines): {counts}", flush=True)

    url = f"https://database.lichess.org/standard/lichess_db_standard_rated_{args.month}.pgn.zst"
    print(f"Streaming {url} (per_band={args.per_band}, skip_first={args.skip_first:,}, band_strides={band_strides})", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    resp, text = stream_url(url)
    t0 = time.time()
    last_log = t0
    last_snap = resumed_count

    def iter_raw_games(stream):
        """Yield (headers_dict, raw_pgn_text) rapidly without parsing non-matching movetext."""
        headers: dict[str, str] = {}
        buf: list[str] = []
        in_moves = False
        for line in stream:
            if line.startswith("[") and not in_moves:
                buf.append(line)
                # Fast extract [Key "Value"]
                q1 = line.find('"')
                if q1 > 1:
                    k = line[1:q1].strip()
                    q2 = line.rfind('"')
                    if q2 > q1:
                        headers[k] = line[q1 + 1:q2]
                continue
            if not line.strip():
                if not in_moves and headers:
                    in_moves = True
                    buf.append(line)
                    continue
                if in_moves:
                    yield headers, "".join(buf)
                    headers = {}
                    buf = []
                    in_moves = False
                continue
            buf.append(line)
        if headers:
            yield headers, "".join(buf)

    try:
        mode = "a" if args.append and args.out.exists() else "w"
        with open(args.out, mode, encoding="utf-8") as fout:
            for h, raw_pgn in iter_raw_games(text):
                if all(c >= args.per_band for c in counts.values()):
                    break
                if scanned >= args.max_scanned:
                    break
                scanned += 1
                if scanned <= args.skip_first:
                    if scanned % 100_000 == 0:
                        print(f"  [{time.time() - t0:6.1f}s] skipped {scanned:,}/{args.skip_first:,} games", flush=True)
                    continue
                if "Rated Blitz game" not in h.get("Event", ""):
                    skips["not_blitz"] = skips.get("not_blitz", 0) + 1
                    continue
                if h.get("WhiteTitle") == "BOT" or h.get("BlackTitle") == "BOT":
                    skips["bot"] = skips.get("bot", 0) + 1
                    continue
                if h.get("Variant", "Standard") != "Standard":
                    skips["variant"] = skips.get("variant", 0) + 1
                    continue
                term_hdr = h.get("Termination", "")
                if term_hdr == "Time forfeit":
                    skips["timeout"] = skips.get("timeout", 0) + 1
                    continue
                if term_hdr != "Normal":
                    skips[f"term_{term_hdr}"] = skips.get(f"term_{term_hdr}", 0) + 1
                    continue
                try:
                    we, be = int(h.get("WhiteElo", -1)), int(h.get("BlackElo", -1))
                except ValueError:
                    skips["bad_elo"] = skips.get("bad_elo", 0) + 1
                    continue

                band = None
                for name, lo, hi in DEFAULT_BANDS:
                    if counts[name] < args.per_band and lo <= we <= hi and lo <= be <= hi:
                        band = name
                        break
                if band is None:
                    continue

                site = h.get("Site", "")
                gid = site.rstrip("/").split("/")[-1] if site else ""
                if gid and gid in seen_ids:
                    skips["dup_resumed"] = skips.get("dup_resumed", 0) + 1
                    continue

                seen_match[band] += 1
                st_b = band_strides[band]
                if st_b > 1 and (seen_match[band] - 1) % st_b != 0:
                    continue

                game = chess.pgn.read_game(io.StringIO(raw_pgn))
                if game is None:
                    continue
                rec, err = extract_game(game, band, args.min_plies, args.clock_cutoff, eco_tbl)
                if err is not None:
                    skips[err] = skips.get(err, 0) + 1
                    continue

                fout.write(json.dumps(rec, separators=(",", ":")) + "\n")
                fout.flush()
                if rec["game_id"]:
                    seen_ids.add(rec["game_id"])
                records.append(rec)
                counts[band] += 1
                stamp = f"{rec['utc_date']}T{rec['utc_time']}"
                if utc_min is None or stamp < utc_min:
                    utc_min = stamp
                if utc_max is None or stamp > utc_max:
                    utc_max = stamp

                if len(records) - last_snap >= 100:
                    snap_path = args.out.with_name("real_stats.json")
                    snap_tmp = snap_path.with_suffix(".json.tmp")
                    snap_tmp.write_text(json.dumps(compute_stats(records), indent=2) + "\n", encoding="utf-8")
                    snap_tmp.replace(snap_path)
                    last_snap = len(records)

                now = time.time()
                if now - last_log >= 15.0:
                    print(f"  [{now - t0:6.1f}s] scanned={scanned:,} collected={counts}", flush=True)
                    last_log = now

                if all(c >= args.per_band for c in counts.values()):
                    break
    finally:
        text.close()
        try:
            resp.terminate()
            resp.wait(timeout=5)
        except Exception:
            pass

    stats = compute_stats(records)
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    meta = {
        "source": url,
        "month": args.month,
        "bands": [{"name": n, "lo": lo, "hi": hi} for n, lo, hi in DEFAULT_BANDS],
        "per_band_target": args.per_band,
        "collected": counts,
        "skip_first": args.skip_first,
        "stride": args.stride,
        "band_strides": band_strides,
        "resumed_from_existing_games": resumed_count,
        "min_plies": args.min_plies,
        "clock_cutoff_sec": args.clock_cutoff,
        "scanned_games": scanned,
        "skips": skips,
        "utc_min": utc_min,
        "utc_max": utc_max,
        "elapsed_sec": round(time.time() - t0, 2),
        "sha256": sha,
    }
    args.out.with_name("real_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    args.out.with_name("real_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.1f}s: {counts} (utc {utc_min} .. {utc_max}, sha256={sha[:16]}...)", flush=True)
    for b, s in stats.items():
        print(f"  {b}: n={s['n_games']} term={s['term_frac']} plies={s['mean_plies']} (med {s['median_plies']}) resign_mat_med={s['resign_material_median']}", flush=True)
    return 0 if all(c >= args.per_band for c in counts.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
