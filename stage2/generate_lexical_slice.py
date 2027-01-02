"""Stage 2 lexical capacity slice: Zala's integer GRU + Maia-3 5M FP64 + AC.

Embeds unseen held-out English sentences from `ScramblesOfBabel/paper/data/heldout.txt`
directly into realistic naturally-terminated Maia-3 games (with calibrated resignation
and multi-game spillover), verifying 100.0% exact string round-trip recovery!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
STAGE2 = ROOT / "stage2"
for p in (ROOT, SRC, STAGE2):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from chess_babel import decode_payload_from_games, encode_payload_to_games, parse_clk, resolve_nonce  # noqa: E402
from cipher import derive_key  # noqa: E402
from eco import EcoTable  # noqa: E402
from generate_corpus import BAND_ELOS, load_resign_cfg, load_tc_pool, pick_time_control, stage2_runtime, verify_cuda_model  # noqa: E402
from policies import Maia3Policy  # noqa: E402
from quantize import DEFAULT_T  # noqa: E402
from zala_gru import EXPECTED_SHA256, IntGRU  # noqa: E402

DEFAULT_HELDOUT = Path(r"d:\ScramblesOfBabel\paper\data\heldout.txt")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Zala-GRU lexical chess slice.")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--heldout", type=Path, default=DEFAULT_HELDOUT)
    ap.add_argument("--bands", default="1100_1200,1900_2000")
    ap.add_argument("--messages-per-band", type=int, default=50)
    ap.add_argument("--seed", default="chessbabel-stage2-lexical-v1")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "stage2" / "shards" / "gru_lexical_maia3_ac.jsonl")
    args = ap.parse_args()

    if args.device == "cuda":
        if args.out.resolve().is_relative_to((ROOT / "data" / "stage2").resolve()):
            ap.error("Use --out outside data/stage2, e.g. results/stage2_cuda/shards/gru_lexical_maia3_ac.jsonl")
        if args.out.exists() or args.out.with_name("gru_lexical_meta.json").exists():
            ap.error("CUDA output or metadata already exists. Choose a new --out folder.")
        if not (ROOT / "data" / "stage2" / "real_stats.json").is_file():
            ap.error("Missing data/stage2/real_stats.json")
    runtime_tag = stage2_runtime(args.device)
    gru = IntGRU()
    assert gru.sha256 == EXPECTED_SHA256, "Unexpected gru.sbn SHA-256!"
    held_bytes = args.heldout.read_bytes()
    held_sha = hashlib.sha256(held_bytes).hexdigest()
    lines = [ln.strip() for ln in held_bytes.decode("utf-8").splitlines() if 15 <= len(ln.strip()) <= 100 and all(32 <= ord(c) <= 126 for c in ln.strip())]
    eco_tbl = EcoTable()
    pol = Maia3Policy("maia3-5m", device=args.device, dtype="fp64", use_opening_book=False)
    if args.device == "cuda":
        verify_cuda_model(pol)
    stats_path = ROOT / "data" / "stage2" / "real_stats.json"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    bands = [b.strip() for b in args.bands.split(",") if b.strip()]
    total_games = 0
    summary = {}
    t0 = time.time()

    with open(args.out, "w", encoding="utf-8") as fout:
        for bi, band in enumerate(bands):
            elo = BAND_ELOS[band]
            rcfg = load_resign_cfg(stats_path, band)
            tc_pool = load_tc_pool(stats_path, band)
            # Evenly spaced unseen sentences
            step = max(1, len(lines) // args.messages_per_band)
            msgs = [lines[(i * step + bi * 7) % len(lines)] for i in range(args.messages_per_band)]
            band_games = 0
            band_chars = 0
            band_words = 0
            band_comp_bits = 0
            band_plies = 0
            ok_cnt = 0

            for mi, text in enumerate(msgs):
                key = derive_key(f"{args.seed}|{band}|{mi}")
                nonce, _ = resolve_nonce(None, f"{args.seed}|{band}|{mi}")
                g_base_sec, g_inc_sec = pick_time_control(tc_pool, key, mi)
                payload = gru.compress_text(text)
                games, st = encode_payload_to_games(
                    payload, pol, key, nonce,
                    codec="ac", elo=elo, side="both", T=DEFAULT_T,
                    finish_game=True,
                    base_sec=g_base_sec,
                    inc_sec=g_inc_sec,
                    resign_loss_prob=rcfg["loss_prob"],
                    resign_material=rcfg["material_deficit"],
                    resign_min_ply=rcfg["min_ply"],
                    resign_streak=rcfg["streak"],
                    resign_prob=rcfg["prob"],
                    max_plies_per_game=500,
                    runtime_tag=runtime_tag,
                )
                rec_payload, _ = decode_payload_from_games(games, pol, key, nonce, codec="ac", elo=elo, side="both", T=DEFAULT_T)
                rec_text = gru.decompress_text(rec_payload)
                assert rec_text == text, f"Lexical mismatch on {band} #{mi}: {rec_text!r} != {text!r}"
                ok_cnt += 1

                # Log each generated game cleanly
                for gi, g in enumerate(games):
                    moves_uci = []
                    clocks_after = []
                    node = g
                    while node.variations:
                        nxt = node.variation(0)
                        moves_uci.append(nxt.move.uci())
                        c = parse_clk(nxt.comment)
                        clocks_after.append(int(round(c)) if c is not None else 0)
                        node = nxt
                    raw_end = g.headers.get("EndReason", "")
                    term_norm = raw_end if raw_end in ("checkmate", "resign", "max_plies") else "draw"
                    exporter = chess.pgn.StringExporter(headers=False, variations=False, comments=False)
                    pgn_moves = g.accept(exporter).strip()
                    rec = {
                        "game_id": f"gru_lex_{band}_{mi:04d}_{gi}",
                        "source": "gru_lexical_maia3_ac",
                        "elo_band": band,
                        "white_elo": elo,
                        "black_elo": elo,
                        "time_control": g.headers.get("TimeControl", "180+2"),
                        "pgn_moves": pgn_moves,
                        "moves_uci": moves_uci,
                        "clocks_after": clocks_after,
                        "total_plies": len(moves_uci),
                        "termination_type": term_norm,
                        "raw_end_reason": raw_end,
                        "result": g.headers.get("Result", "*"),
                        "opening_eco": eco_tbl.lookup_moves(moves_uci)[0],
                        "raw_bits_embedded": st["framed_bits"] if gi == 0 else 0,
                        "bits_per_ply": round(st["framed_bits"] / st["total_plies"], 4) if gi == 0 else 0.0,
                        "chars_in_msg": len(text) if gi == 0 else 0,
                        "words_in_msg": len(text.split()) if gi == 0 else 0,
                        "games_for_msg": len(games),
                        "decode_verified": True,
                        "seed": f"{args.seed}|{band}|{mi}",
                        "nonce": nonce.hex(),
                        "payload_sha256": hashlib.sha256(payload).hexdigest(),
                        "weight_trace_sha256": st["weight_trace_sha256"] if gi == 0 else "",
                    }
                    fout.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    band_games += 1
                    total_games += 1
                band_chars += len(text)
                band_words += len(text.split())
                band_comp_bits += len(payload) * 8
                band_plies += st["total_plies"]

                if (mi + 1) % 10 == 0 or mi + 1 == len(msgs):
                    print(f"  [lexical | {band}] {mi + 1}/{len(msgs)} msgs verified ({band_games} games, {time.time() - t0:.1f}s)", flush=True)

            summary[band] = {
                "messages": ok_cnt,
                "games": band_games,
                "mean_games_per_msg": round(band_games / ok_cnt, 3),
                "mean_chars_per_msg": round(band_chars / ok_cnt, 2),
                "mean_words_per_msg": round(band_words / ok_cnt, 2),
                "mean_chars_per_game": round(band_chars / band_games, 2),
                "mean_words_per_game": round(band_words / band_games, 2),
                "gru_bits_per_char": round(band_comp_bits / band_chars, 3),
                "decode_verified_pct": 100.0,
            }

    meta = {
        "heldout_source": str(args.heldout),
        "heldout_sha256": held_sha,
        "gru_sbn_sha256": gru.sha256,
        "runtime": runtime_tag,
        "device": args.device,
        "total_games": total_games,
        "summary": summary,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out.with_name("gru_lexical_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
