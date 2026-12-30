"""Stage 0 Kill-Switch Pilot: rating-capacity trade-off on leak-free Lichess Blitz games.

Evaluates Maia-3 (5M / 23M) and ChessMimic (per-band + common_moves opening overlay)
on matched pre-30s positions from two Elo bands (default: 1200_1300 vs 1900_2000).
Reports entropy H, human cross-entropy CE, calibration gap (CE - H), top-1 accuracy,
phase breakdowns, game-length effects, and T=2^16 floor diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F

from chessmimic_pure import encode_position as cm_encode
from chessmimic_pure import load_chessmimic, predict_batch as cm_predict_batch

ROOT = Path(__file__).resolve().parent.parent
MAIA3_DIR = ROOT / "third_party" / "maia3"
if str(MAIA3_DIR) not in sys.path:
    sys.path.insert(0, str(MAIA3_DIR))

from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board  # noqa: E402
from maia3.model_registry import apply_model_config, resolve_checkpoint_path, resolve_model_spec  # noqa: E402
from maia3.uci import load_model as maia3_load_model  # noqa: E402
from maia3.utils import get_all_possible_moves, mirror_move  # noqa: E402

EPS = 1e-30
FLOOR_16 = 1.0 / 65536.0


def phase_of(ply_1idx: int) -> str:
    if ply_1idx <= 12:
        return "opening"
    if ply_1idx <= 50:
        return "middlegame"
    return "endgame"


def metrics_from_dist(dist: dict[str, float], human_uci: str) -> tuple[float, float, float, bool]:
    """Return (H_bits, CE_bits, p_human, is_top1) in float64."""
    vals = np.fromiter(dist.values(), dtype=np.float64)
    s = vals.sum()
    if s <= 0:
        raise ValueError("Empty probability distribution")
    vals = vals / s
    nz = vals[vals > 0]
    h = float(-np.sum(nz * np.log2(nz)))
    p_h = float(dist.get(human_uci, 0.0) / s)
    ce = float(-math.log2(max(p_h, EPS)))
    top_move = max(dist.items(), key=lambda kv: kv[1])[0]
    return h, ce, p_h, (top_move == human_uci)


def table_dist_for_board(table: dict[str, dict[str, int]], fen: str, board: chess.Board) -> tuple[dict[str, float] | None, int]:
    """Build legal empirical move distribution from ChessMimic common_moves table."""
    raw = table.get(fen)
    if not raw:
        return None, 0
    legal = {mv.uci() for mv in board.legal_moves}
    counts = {u: float(c) for u, c in raw.items() if u in legal and c > 0}
    total = int(sum(counts.values()))
    if total <= 0:
        return None, 0
    # Keep zero-probability legal moves excluded from CE? No, evaluate with EPS floor
    # only if the human played a move unseen in the empirical table.
    return {u: c / total for u, c in counts.items()}, total


def load_games(path: Path, max_per_band: int | None = None) -> dict[str, list[dict]]:
    by_band: dict[str, list[dict]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            g = json.loads(line)
            b = g["band"]
            lst = by_band.setdefault(b, [])
            if max_per_band is None or len(lst) < max_per_band:
                lst.append(g)
    return by_band


def build_maia3(alias: str, device: str):
    class Cfg:
        pass

    cfg = Cfg()
    cfg.device = device
    cfg.trust_checkpoint = False
    spec = resolve_model_spec(alias)
    apply_model_config(cfg, spec)
    cfg.checkpoint_path = resolve_checkpoint_path(spec)
    print(f"Loaded {spec.display_name} from {cfg.checkpoint_path}", flush=True)
    model = maia3_load_model(cfg)
    all_moves = get_all_possible_moves()
    all_moves_dict = {m: i for i, m in enumerate(all_moves)}
    return cfg, model, all_moves, all_moves_dict


@torch.no_grad()
def eval_maia3_band(
    cfg,
    model,
    all_moves: list[str],
    all_moves_dict: dict[str, int],
    games: list[dict],
    batch_size: int,
    device: str,
    model_label: str,
    band: str,
) -> list[dict]:
    rows: list[dict] = []
    buf: list[tuple[torch.Tensor, int, int, torch.Tensor, str, dict]] = []
    t0 = time.time()

    def flush():
        if not buf:
            return
        toks = torch.stack([x[0] for x in buf]).to(device)
        selos = torch.tensor([x[1] for x in buf], dtype=torch.long, device=device)
        oelos = torch.tensor([x[2] for x in buf], dtype=torch.long, device=device)
        masks = torch.stack([x[3] for x in buf]).to(device)
        logits_move, _, _ = model(toks, selos, oelos)
        logits_move = logits_move.float().masked_fill(~masks, float("-inf"))
        probs = F.softmax(logits_move, dim=-1).cpu().numpy()
        for i, (_, _, _, mask_cpu, human_uci, meta) in enumerate(buf):
            idxs = np.nonzero(mask_cpu.numpy())[0]
            # Convert back only for legal moves (avoid dict overhead on 1800+ illegals)
            dist = {}
            is_black = meta["is_black"]
            for idx in idxs:
                u = all_moves[int(idx)]
                if is_black:
                    u = mirror_move(u)
                dist[u] = float(probs[i, idx])
            h, ce, p_h, top1 = metrics_from_dist(dist, human_uci)
            rows.append({
                "model": model_label,
                "band": band,
                "game_id": meta["game_id"],
                "ply": meta["ply"],
                "phase": phase_of(meta["ply"]),
                "H": h,
                "CE": ce,
                "gap": ce - h,
                "p_human": p_h,
                "top1": int(top1),
                "n_legal": meta["n_legal"],
                "total_plies": meta["total_plies"],
                "pre_cutoff_plies": meta["pre_cutoff_plies"],
                "in_table": 0,
                "table_hits_total": 0,
                "H_book": h,
                "CE_book": ce,
                "p_human_book": p_h,
                "top1_book": int(top1),
                "book_unseen_human": 0,
            })
        buf.clear()

    for gi, g in enumerate(games, 1):
        board = chess.Board()
        hist = deque(maxlen=cfg.history)
        hist.append(tokenize_board(board))
        for ply0, mv_uci in enumerate(g["moves"]):
            if not g["pre_cutoff"][ply0]:
                break
            is_black = board.turn == chess.BLACK
            self_elo = g["black_elo"] if is_black else g["white_elo"]
            oppo_elo = g["white_elo"] if is_black else g["black_elo"]
            tok = get_historical_tokens(hist, cfg, base=0.0, inc=0.0, clk_left_before=0.0, clk_ponder=0.0)
            mask = get_legal_moves_mask(board, all_moves_dict)
            buf.append((
                tok,
                self_elo,
                oppo_elo,
                mask,
                mv_uci,
                {
                    "game_id": g["game_id"],
                    "ply": ply0 + 1,
                    "is_black": is_black,
                    "n_legal": board.legal_moves.count(),
                    "total_plies": g["total_plies"],
                    "pre_cutoff_plies": g["pre_cutoff_plies"],
                },
            ))
            if len(buf) >= batch_size:
                flush()
            board.push(chess.Move.from_uci(mv_uci))
            hist.append(tokenize_board(board))
        if gi % 50 == 0 or gi == len(games):
            flush()
            print(f"  [{model_label} | {band}] {gi}/{len(games)} games, {len(rows):,} plies, {time.time() - t0:.1f}s", flush=True)
    flush()
    return rows


def eval_chessmimic_band(
    model_dir: Path,
    games: list[dict],
    batch_size: int,
    device: str,
    band: str,
) -> list[dict]:
    t_load = time.time()
    model, meta_sc, table = load_chessmimic(model_dir, device=device)
    print(f"Loaded ChessMimic {model_dir.name} ({len(table):,} common positions) in {time.time() - t_load:.1f}s", flush=True)

    rows: list[dict] = []
    buf: list[dict] = []
    t0 = time.time()

    def flush():
        if not buf:
            return
        dists = cm_predict_batch(model, meta_sc, buf, device=device)
        for it, dist in zip(buf, dists):
            h, ce, p_h, top1 = metrics_from_dist(dist, it["human_uci"])
            tdist, ttotal = it["tdist"], it["ttotal"]
            if tdist is not None:
                in_tab = 1
                unseen = 0 if it["human_uci"] in tdist else 1
                # Proper Empirical-Bayes blend: table weight n/(n+5), neural prior 5/(n+5).
                # Avoids infinite CE on rare legal moves absent from finite empirical counts
                # while keeping a valid probability distribution summing to 1.
                w_tab = ttotal / (ttotal + 5.0)
                blended = {u: (1.0 - w_tab) * p + w_tab * tdist.get(u, 0.0) for u, p in dist.items()}
                hb, ceb, phb, t1b = metrics_from_dist(blended, it["human_uci"])
            else:
                in_tab = 0
                hb, ceb, phb, t1b, unseen = h, ce, p_h, int(top1), 0
            rows.append({
                "model": "chessmimic",
                "band": band,
                "game_id": it["game_id"],
                "ply": it["ply"],
                "phase": phase_of(it["ply"]),
                "H": h,
                "CE": ce,
                "gap": ce - h,
                "p_human": p_h,
                "top1": int(top1),
                "n_legal": len(it["legal_uci"]),
                "total_plies": it["total_plies"],
                "pre_cutoff_plies": it["pre_cutoff_plies"],
                "in_table": in_tab,
                "table_hits_total": ttotal,
                "H_book": hb,
                "CE_book": ceb,
                "p_human_book": phb,
                "top1_book": int(t1b),
                "book_unseen_human": unseen,
            })
        buf.clear()

    for gi, g in enumerate(games, 1):
        board = chess.Board()
        recent: list[str] = []
        for ply0, mv_uci in enumerate(g["moves"]):
            if not g["pre_cutoff"][ply0]:
                break
            fen = board.fen()
            is_black = board.turn == chess.BLACK
            rating = g["black_elo"] if is_black else g["white_elo"]
            rm, fen_tok, mask, legal_uci = cm_encode(fen, recent, board)
            tdist, ttotal = table_dist_for_board(table, fen, board)
            buf.append({
                "rm": rm,
                "fen_tok": fen_tok,
                "mask": mask,
                "legal_uci": legal_uci,
                "rating": float(rating),
                "clock_time": float(g["clocks_before"][ply0]),
                "human_uci": mv_uci,
                "game_id": g["game_id"],
                "ply": ply0 + 1,
                "total_plies": g["total_plies"],
                "pre_cutoff_plies": g["pre_cutoff_plies"],
                "tdist": tdist,
                "ttotal": ttotal,
            })
            if len(buf) >= batch_size:
                flush()
            recent.append(mv_uci)
            board.push(chess.Move.from_uci(mv_uci))
        if gi % 50 == 0 or gi == len(games):
            flush()
            print(f"  [chessmimic | {band}] {gi}/{len(games)} games, {len(rows):,} plies, {time.time() - t0:.1f}s", flush=True)
    flush()
    return rows


def mean_se(xs: list[float]) -> tuple[float, float]:
    arr = np.asarray(xs, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0
    m = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return m, se


def summarize(rows: list[dict], games: list[dict], use_book: bool = False) -> dict:
    h_key = "H_book" if use_book else "H"
    ce_key = "CE_book" if use_book else "CE"
    p_key = "p_human_book" if use_book else "p_human"
    t1_key = "top1_book" if use_book else "top1"

    n_plies = len(rows)
    h_mean, h_se = mean_se([r[h_key] for r in rows])
    ce_mean, ce_se = mean_se([r[ce_key] for r in rows])
    gap_mean, gap_se = mean_se([r[ce_key] - r[h_key] for r in rows])
    top1 = float(np.mean([r[t1_key] for r in rows])) if n_plies else 0.0
    below_floor = sum(1 for r in rows if r[p_key] < FLOOR_16)
    min_p = min((r[p_key] for r in rows), default=0.0)

    # Group by game for game-level totals and SEs (proper unit of independence)
    by_game: dict[str, list[dict]] = {}
    for r in rows:
        by_game.setdefault(r["game_id"], []).append(r)
    game_h_pre = [sum(r[h_key] for r in rs) for rs in by_game.values()]
    game_ce_pre = [sum(r[ce_key] for r in rs) for rs in by_game.values()]
    game_plies_pre = [len(rs) for rs in by_game.values()]
    game_plies_full = [g["total_plies"] for g in games]
    game_h_proj = [h_mean * g["total_plies"] for g in games]

    phases = {}
    for ph in ("opening", "middlegame", "endgame"):
        sub = [r for r in rows if r["phase"] == ph]
        if not sub:
            continue
        ph_h, ph_h_se = mean_se([r[h_key] for r in sub])
        ph_ce, ph_ce_se = mean_se([r[ce_key] for r in sub])
        phases[ph] = {
            "plies": len(sub),
            "H": ph_h,
            "H_se": ph_h_se,
            "CE": ph_ce,
            "CE_se": ph_ce_se,
            "gap": ph_ce - ph_h,
            "top1": float(np.mean([r[t1_key] for r in sub])),
            "table_cov": float(np.mean([r["in_table"] for r in sub])),
        }

    # Check table coverage & unseen human moves (meaningful for chessmimic_book)
    tab_rows = [r for r in rows if r["in_table"] == 1]
    unseen_rows = [r for r in tab_rows if r["book_unseen_human"] == 1]

    return {
        "n_games": len(by_game),
        "n_plies_pre30": n_plies,
        "H": h_mean,
        "H_se": h_se,
        "CE": ce_mean,
        "CE_se": ce_se,
        "gap": gap_mean,
        "gap_se": gap_se,
        "top1": top1,
        "mean_plies_pre30": mean_se(game_plies_pre)[0],
        "mean_plies_pre30_se": mean_se(game_plies_pre)[1],
        "mean_plies_full": mean_se(game_plies_full)[0],
        "mean_plies_full_se": mean_se(game_plies_full)[1],
        "median_plies_full": float(np.median(game_plies_full)) if game_plies_full else 0.0,
        "median_plies_pre30": float(np.median(game_plies_pre)) if game_plies_pre else 0.0,
        "bits_H_pre30_per_game": mean_se(game_h_pre)[0],
        "bits_H_pre30_per_game_se": mean_se(game_h_pre)[1],
        "bits_CE_pre30_per_game": mean_se(game_ce_pre)[0],
        "bits_CE_pre30_per_game_se": mean_se(game_ce_pre)[1],
        "bits_H_full_projected": mean_se(game_h_proj)[0],
        "bits_H_full_projected_se": mean_se(game_h_proj)[1],
        "min_p_human": min_p,
        "below_2e16_count": below_floor,
        "below_2e16_frac": (below_floor / n_plies) if n_plies else 0.0,
        "table_coverage": (len(tab_rows) / n_plies) if n_plies else 0.0,
        "table_unseen_human_count": len(unseen_rows),
        "table_unseen_human_frac": (len(unseen_rows) / len(tab_rows)) if tab_rows else 0.0,
        "phases": phases,
    }


def write_markdown_report(summary: dict, out_path: Path) -> None:
    lines = [
        "# Stage 0 Kill-Switch Pilot Results",
        "",
        f"- **Dataset:** `{summary['input']}` ({summary['max_per_band'] or 'all'} games/band, pre-30s positions only)",
        f"- **Device:** `{summary['device']}`, PyTorch `{summary['torch_version']}`",
        "",
        "## Headline Metrics",
        "",
        "| Model | Band | Games | Pre-30s Plies | H (b/ply) | CE (b/ply) | Gap CE−H | Top-1 | Mean Plies (pre-30s / full) | Total H bits/game (pre-30s / full proj.) | p < 2⁻¹⁶ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_name, bands_dict in summary["results"].items():
        for band, s in sorted(bands_dict.items()):
            lines.append(
                f"| `{model_name}` | `{band}` | {s['n_games']} | {s['n_plies_pre30']:,} "
                f"| {s['H']:.3f} ± {s['H_se']:.3f} | {s['CE']:.3f} ± {s['CE_se']:.3f} "
                f"| {s['gap']:+.3f} | {s['top1']*100:.1f}% "
                f"| {s['mean_plies_pre30']:.1f} / {s['mean_plies_full']:.1f} "
                f"| {s['bits_H_pre30_per_game']:.1f} / {s['bits_H_full_projected']:.1f} "
                f"| {s['below_2e16_count']} ({s['below_2e16_frac']*100:.2f}%) |"
            )
    if "chessmimic_book" in summary["results"]:
        lines.extend(["", "> `chessmimic_book` blends ChessMimic's empirical `common_moves` table with the neural prior using weight `n / (n + 5)` so rare unseen human moves stay properly scored. Table coverage & raw unseen human-move rate:"])
        for band, s in sorted(summary["results"]["chessmimic_book"].items()):
            lines.append(f"> - `{band}`: covered {s['table_coverage']*100:.1f}% of pre-30s plies; raw table unseen human moves among covered plies: {s['table_unseen_human_count']} ({s['table_unseen_human_frac']*100:.2f}%).")

    lines.extend(["", "## Kill-Switch Comparison (Low Elo − High Elo)", ""])
    lines.append("| Model | ΔH (b/ply) | ΔCE (b/ply) | Δ(pre-30s bits/game) | Δ(full proj. bits/game) | Δ(mean full plies) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for model_name, bands_dict in summary["results"].items():
        keys = sorted(bands_dict.keys())
        if len(keys) < 2:
            continue
        lo, hi = bands_dict[keys[0]], bands_dict[keys[-1]]
        lines.append(
            f"| `{model_name}` | {lo['H'] - hi['H']:+.3f} | {lo['CE'] - hi['CE']:+.3f} "
            f"| {lo['bits_H_pre30_per_game'] - hi['bits_H_pre30_per_game']:+.1f} "
            f"| {lo['bits_H_full_projected'] - hi['bits_H_full_projected']:+.1f} "
            f"| {lo['mean_plies_full'] - hi['mean_plies_full']:+.1f} |"
        )

    lines.extend(["", "## Phase Breakdown", ""])
    lines.append("| Model | Band | Phase | Plies | H | CE | Gap | Top-1 | Table Cov. |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for model_name, bands_dict in summary["results"].items():
        for band, s in sorted(bands_dict.items()):
            for ph in ("opening", "middlegame", "endgame"):
                p = s["phases"].get(ph)
                if not p:
                    continue
                lines.append(
                    f"| `{model_name}` | `{band}` | {ph} | {p['plies']:,} "
                    f"| {p['H']:.3f} | {p['CE']:.3f} | {p['gap']:+.3f} | {p['top1']*100:.1f}% | {p['table_cov']*100:.1f}% |"
                )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 0 entropy & cross-entropy pilot.")
    ap.add_argument("--input", type=Path, default=Path("data/lichess_2026-11_pilot.jsonl"))
    ap.add_argument("--models", default="maia3-5m,chessmimic", help="Comma-separated: maia3-5m,maia3-23m,chessmimic")
    ap.add_argument("--max-per-band", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--threads", type=int, default=0, help="0 = PyTorch default")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--save-csv", action="store_true", help="Also write per-ply CSV")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    by_band = load_games(args.input, max_per_band=args.max_per_band)
    bands = sorted(by_band.keys())
    print(f"Loaded {sum(len(v) for v in by_band.values())} games across bands: { {b: len(by_band[b]) for b in bands} }", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "stage0_summary.json"
    report_path = args.out_dir / "stage0_summary.md"
    results: dict[str, dict[str, dict]] = {}
    csv_rows: list[dict] = []

    model_list = [m.strip() for m in args.models.split(",") if m.strip()]
    t_all = time.time()

    def flush_summary():
        snap = {
            "input": str(args.input),
            "max_per_band": args.max_per_band,
            "device": args.device,
            "torch_version": torch.__version__,
            "elapsed_sec": round(time.time() - t_all, 2),
            "results": results,
        }
        summary_path.write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")
        write_markdown_report(snap, report_path)

    for mname in model_list:
        if mname.startswith("maia3-"):
            cfg, model, all_moves, all_moves_dict = build_maia3(mname, args.device)
            results[mname] = {}
            for b in bands:
                rows = eval_maia3_band(cfg, model, all_moves, all_moves_dict, by_band[b], args.batch_size, args.device, mname, b)
                results[mname][b] = summarize(rows, by_band[b], use_book=False)
                flush_summary()
                if args.save_csv:
                    csv_rows.extend(rows)
            del model
        elif mname == "chessmimic":
            results["chessmimic"] = {}
            results["chessmimic_book"] = {}
            cm_root = ROOT / "third_party" / "1e4_ai" / "backend" / "models" / "move_model"
            for b in bands:
                mdir = cm_root / f"{b}_brier"
                if not (mdir / "model.ckpt").exists():
                    print(f"SKIP ChessMimic band {b}: missing {mdir / 'model.ckpt'}", flush=True)
                    continue
                rows = eval_chessmimic_band(mdir, by_band[b], args.batch_size, args.device, b)
                results["chessmimic"][b] = summarize(rows, by_band[b], use_book=False)
                results["chessmimic_book"][b] = summarize(rows, by_band[b], use_book=True)
                flush_summary()
                if args.save_csv:
                    csv_rows.extend(rows)
        else:
            raise ValueError(f"Unknown model key: {mname}")

    flush_summary()

    if args.save_csv and csv_rows:
        csv_path = args.out_dir / "stage0_per_ply.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
        print(f"Wrote per-ply CSV: {csv_path} ({len(csv_rows):,} rows)", flush=True)

    print("\n" + report_path.read_text(encoding="utf-8"), flush=True)
    print(f"Finished Stage 0 in {time.time() - t_all:.1f}s -> {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
