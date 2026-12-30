"""Deterministic Stockfish-Weighted move policy (Baseline 2: engine-stego).

Uses a fixed node budget (never wall-clock time) with MultiPV softmax over
centipawn evaluations, so encoding and decoding stay 100% reproducible.
"""

from __future__ import annotations

import math
from pathlib import Path

import chess
import chess.engine

DEFAULT_SF = Path(__file__).resolve().parent.parent / "third_party" / "stockfish"


def find_stockfish() -> Path:
    exes = sorted(DEFAULT_SF.rglob("stockfish*.exe"))
    if not exes:
        exes = sorted(DEFAULT_SF.rglob("stockfish*"))
        exes = [p for p in exes if p.is_file() and p.suffix in ("", ".exe")]
    if not exes:
        raise FileNotFoundError(f"No Stockfish binary found under {DEFAULT_SF}")
    return exes[0]


def _score_to_cp(score: chess.engine.PovScore, pov_color: chess.Color) -> float:
    s = score.pov(pov_color)
    if s.is_mate():
        m = s.mate()
        assert m is not None
        if m > 0:
            return 10000.0 - 100.0 * min(m, 50)
        return -10000.0 + 100.0 * min(abs(m), 50)
    cp = s.score()
    return float(cp) if cp is not None else 0.0


class StockfishWeightedPolicy:
    """Softmax over top-MultiPV Stockfish centipawn scores with fixed node budget."""

    def __init__(
        self,
        sf_path: Path | None = None,
        nodes: int = 2000,
        multipv: int = 8,
        temp_cp: float = 50.0,
        hash_mb: int = 32,
    ):
        self.sf_path = Path(sf_path) if sf_path else find_stockfish()
        self.nodes = nodes
        self.multipv = multipv
        self.temp_cp = temp_cp
        self.engine = chess.engine.SimpleEngine.popen_uci(str(self.sf_path))
        self.engine.configure({"Threads": 1, "Hash": hash_mb})
        self.dtype = f"sf-n{nodes}-mpv{multipv}-t{int(temp_cp)}"
        self.name = f"stockfish_ac_n{nodes}"

    def close(self) -> None:
        try:
            self.engine.quit()
        except Exception:
            pass

    def probs_and_wdl(
        self,
        board: chess.Board,
        history_boards: list[chess.Board],
        move_history_uci: list[str],
        self_elo: int,
        oppo_elo: int,
        clock_sec: float = 180.0,
    ) -> tuple[dict[str, float], tuple[float, float, float] | None]:
        n_legal = board.legal_moves.count()
        k = min(self.multipv, n_legal)
        # Fresh `game=object()` sends `ucinewgame`, clearing Stockfish's TT so every
        # position's fixed-node MultiPV eval is stateless and 100% reproducible on decode!
        infos = self.engine.analyse(board, chess.engine.Limit(nodes=self.nodes), multipv=k, game=object())
        if isinstance(infos, dict):
            infos = [infos]
        scored: dict[str, float] = {}
        for info in infos:
            pv = info.get("pv")
            sc = info.get("score")
            if not pv or sc is None:
                continue
            u = pv[0].uci()
            if u not in scored:
                scored[u] = _score_to_cp(sc, board.turn)
        if not scored:
            legal = [m.uci() for m in board.legal_moves]
            p = 1.0 / len(legal)
            return {u: p for u in legal}, None

        top_cp = max(scored.values())
        wts = {u: math.exp(max(-50.0, (cp - top_cp) / self.temp_cp)) for u, cp in scored.items()}
        tot = sum(wts.values())
        dist = {u: w / tot for u, w in wts.items()}

        # Simple logistic WDL proxy from best cp (only used for resignation matching)
        win_est = 1.0 / (1.0 + math.exp(-top_cp / 250.0))
        loss_est = 1.0 - win_est
        wdl = (win_est, 0.0, loss_est)
        return dist, wdl

    def probs(self, *args, **kwargs) -> dict[str, float]:
        return self.probs_and_wdl(*args, **kwargs)[0]
