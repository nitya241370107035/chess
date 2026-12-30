"""Exact Lichess ECO lookup from data/eco/{a..e}.tsv (lichess-org/chess-openings)."""

from __future__ import annotations

from pathlib import Path

import chess

ECO_DIR = Path(__file__).resolve().parent.parent / "data" / "eco"


class EcoTable:
    """Longest-prefix opening lookup keyed by board EPD (first 4 FEN fields)."""

    def __init__(self, eco_dir: Path = ECO_DIR):
        self.by_epd: dict[str, tuple[str, str]] = {}
        for name in ("a.tsv", "b.tsv", "c.tsv", "d.tsv", "e.tsv"):
            p = eco_dir / name
            if not p.exists():
                continue
            with open(p, "r", encoding="utf-8") as f:
                header = f.readline()  # eco \t name \t pgn
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 3:
                        continue
                    eco, op_name, pgn_str = parts[0], parts[1], parts[2]
                    board = chess.Board()
                    ok = True
                    for tok in pgn_str.split():
                        if tok.endswith(".") or tok[0].isdigit():
                            continue
                        try:
                            board.push_san(tok)
                        except Exception:
                            ok = False
                            break
                    if ok:
                        epd = " ".join(board.fen().split()[:4])
                        self.by_epd[epd] = (eco, op_name)

    def lookup_moves(self, moves_uci: list[str], max_ply: int = 24) -> tuple[str, str]:
        if not self.by_epd:
            return "", ""
        board = chess.Board()
        best = ("", "")
        for u in moves_uci[:max_ply]:
            try:
                board.push(chess.Move.from_uci(u))
            except Exception:
                break
            epd = " ".join(board.fen().split()[:4])
            hit = self.by_epd.get(epd)
            if hit is not None:
                best = hit
        return best
