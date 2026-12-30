"""Swappable policy providers for ChessBabel v2.

Key Stage 1 hardening fix:
- Standard PyTorch CPU FP32 drifts across thread counts (1 vs 4 vs 12 threads) by
  up to 6.3e-7 on Maia-3 5M — enough to shift T = 2**24 (and even T = 2**16)
  integer weights and break AC/iMEC decoding!
- Defaulting to IEEE-754 `dtype="fp64"` plus `configure_determinism()`
  (`threads=1`, `use_deterministic_algorithms(True)`) collapses thread drift by
  ~8 orders of magnitude (~2.5e-15), giving identical T = 2**24 weights across
  1, 4, and 12 threads.
"""

from __future__ import annotations

import os
import sys
import warnings
from collections import deque
from pathlib import Path
from typing import Protocol

import chess
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
MAIA3_DIR = ROOT / "third_party" / "maia3"
for p in (SCRIPTS_DIR, MAIA3_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def configure_determinism(threads: int = 1) -> str:
    """Lock canonical CPU runtime settings and return a human-readable tag."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
    return f"torch-{torch.__version__}-cpu-t{threads}-det"


class PolicyProvider(Protocol):
    name: str
    dtype: str
    def probs_and_wdl(
        self,
        board: chess.Board,
        history_boards: list[chess.Board],
        move_history_uci: list[str],
        self_elo: int,
        oppo_elo: int,
        clock_sec: float = 180.0,
    ) -> tuple[dict[str, float], tuple[float, float, float] | None]: ...


class UniformLegalPolicy:
    """Baseline 1 (chess-steg style): uniform over all legal moves."""

    name = "uniform"
    dtype = "exact"

    def probs_and_wdl(
        self,
        board: chess.Board,
        history_boards: list[chess.Board],
        move_history_uci: list[str],
        self_elo: int,
        oppo_elo: int,
        clock_sec: float = 180.0,
    ) -> tuple[dict[str, float], tuple[float, float, float] | None]:
        legal = [m.uci() for m in board.legal_moves]
        p = 1.0 / len(legal)
        return {u: p for u in legal}, None

    def probs(self, *args, **kwargs) -> dict[str, float]:
        return self.probs_and_wdl(*args, **kwargs)[0]


def _load_opening_book(band_dir: Path) -> dict[str, dict[str, int]]:
    from chessmimic_pure import load_common_moves
    return load_common_moves(band_dir)


def _apply_opening_book(
    neural_dist: dict[str, float],
    table: dict[str, dict[str, int]],
    board: chess.Board,
    blend_alpha: float = 5.0,
) -> dict[str, float]:
    """Empirical-Bayes blend `n/(n+alpha) * P_book + alpha/(n+alpha) * P_neural`."""
    raw = table.get(board.fen())
    if not raw:
        return neural_dist
    counts = {u: float(c) for u, c in raw.items() if u in neural_dist and c > 0}
    tot = sum(counts.values())
    if tot <= 0:
        return neural_dist
    w_tab = tot / (tot + blend_alpha)
    return {u: (1.0 - w_tab) * p + w_tab * (counts.get(u, 0.0) / tot) for u, p in neural_dist.items()}


class Maia3Policy:
    """Maia-3 Chessformer policy (FP64 default, optional INT8 & opening-book overlay)."""

    def __init__(
        self,
        alias: str = "maia3-5m",
        device: str = "cpu",
        dtype: str = "fp64",
        use_opening_book: bool = False,
        book_band: str = "1200_1300",
        book_max_ply: int = 10,
        book_alpha: float = 5.0,
        dynamic_int8: bool = False,
    ):
        from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
        from maia3.model_registry import apply_model_config, resolve_checkpoint_path, resolve_model_spec
        from maia3.uci import load_model as maia3_load_model
        from maia3.utils import get_all_possible_moves, mirror_move

        self._get_hist = get_historical_tokens
        self._get_mask = get_legal_moves_mask
        self._tok_board = tokenize_board
        self._mirror = mirror_move

        class Cfg:
            pass

        cfg = Cfg()
        cfg.device = device
        cfg.trust_checkpoint = False
        spec = resolve_model_spec(alias)
        apply_model_config(cfg, spec)
        cfg.checkpoint_path = resolve_checkpoint_path(spec)
        model = maia3_load_model(cfg)
        if dynamic_int8:
            dtype = "int8"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                model = torch.ao.quantization.quantize_dynamic(
                    model, {torch.nn.Linear}, dtype=torch.qint8
                )
            model.eval()
        elif dtype == "fp64":
            model = model.double()
            model.eval()
        self.cfg = cfg
        self.model = model
        self.device = device
        self.dtype = dtype
        self.dynamic_int8 = dynamic_int8
        self.all_moves = get_all_possible_moves()
        self.all_moves_dict = {m: i for i, m in enumerate(self.all_moves)}
        self.use_opening_book = use_opening_book
        self.book_max_ply = book_max_ply
        self.book_alpha = book_alpha
        self.book = {}
        if use_opening_book:
            cm_dir = ROOT / "third_party" / "1e4_ai" / "backend" / "models" / "move_model" / f"{book_band}_brier"
            self.book = _load_opening_book(cm_dir)
        self.name = f"{alias}{'_int8' if dynamic_int8 else ('_fp64' if dtype == 'fp64' else '')}{'_book' if use_opening_book else ''}"

    @torch.no_grad()
    def probs_and_wdl(
        self,
        board: chess.Board,
        history_boards: list[chess.Board],
        move_history_uci: list[str],
        self_elo: int,
        oppo_elo: int,
        clock_sec: float = 180.0,
    ) -> tuple[dict[str, float], tuple[float, float, float]]:
        hist_slice = history_boards[-(self.cfg.history - 1):] if self.cfg.history > 1 else []
        dq = deque((self._tok_board(b) for b in [*hist_slice, board]), maxlen=self.cfg.history)
        tok = self._get_hist(dq, self.cfg, base=0.0, inc=0.0, clk_left_before=0.0, clk_ponder=0.0)
        tok = (tok.double() if self.dtype == "fp64" else tok).unsqueeze(0).to(self.device)
        selos = torch.tensor([self_elo], dtype=torch.long, device=self.device)
        oelos = torch.tensor([oppo_elo], dtype=torch.long, device=self.device)
        mask = self._get_mask(board, self.all_moves_dict).to(self.device)
        logits_move, logits_value, _ = self.model(tok, selos, oelos)
        logits = (logits_move[0].double() if self.dtype == "fp64" else logits_move[0].float()).masked_fill(~mask, float("-inf"))
        p = F.softmax(logits, dim=-1).cpu().numpy()
        # Maia-3 value head order is [loss, draw, win] for side to move -> return (win, draw, loss)
        v_probs = F.softmax(logits_value[0].double() if self.dtype == "fp64" else logits_value[0].float(), dim=-1).cpu().numpy()
        wdl = (float(v_probs[2]), float(v_probs[1]), float(v_probs[0]))
        is_black = board.turn == chess.BLACK
        dist: dict[str, float] = {}
        for idx in np.nonzero(mask.cpu().numpy())[0]:
            u = self.all_moves[int(idx)]
            if is_black:
                u = self._mirror(u)
            dist[u] = float(p[idx])
        ply_1 = len(move_history_uci) + 1
        if self.use_opening_book and ply_1 <= self.book_max_ply:
            dist = _apply_opening_book(dist, self.book, board, self.book_alpha)
        return dist, wdl

    def probs(self, *args, **kwargs) -> dict[str, float]:
        return self.probs_and_wdl(*args, **kwargs)[0]


class ChessMimicPolicy:
    """ChessMimic per-100-Elo policy (FP64 default, optional opening-book toggle)."""

    def __init__(
        self,
        band: str = "1200_1300",
        device: str = "cpu",
        dtype: str = "fp64",
        use_opening_book: bool = True,
        book_max_ply: int = 10,
        book_alpha: float = 5.0,
    ):
        from chessmimic_pure import encode_position, load_chessmimic, predict_batch
        self._encode = encode_position
        self._predict_batch = predict_batch
        cm_dir = ROOT / "third_party" / "1e4_ai" / "backend" / "models" / "move_model" / f"{band}_brier"
        self.model, self.meta, self.book = load_chessmimic(cm_dir, device=device, dtype=dtype)
        self.band = band
        self.device = device
        self.dtype = dtype
        self.use_opening_book = use_opening_book
        self.book_max_ply = book_max_ply
        self.book_alpha = book_alpha
        self.name = f"chessmimic_{band}{'_fp64' if dtype == 'fp64' else ''}{'_book' if use_opening_book else ''}"

    def probs_and_wdl(
        self,
        board: chess.Board,
        history_boards: list[chess.Board],
        move_history_uci: list[str],
        self_elo: int,
        oppo_elo: int,
        clock_sec: float = 180.0,
    ) -> tuple[dict[str, float], tuple[float, float, float] | None]:
        rm, fen_tok, mask, legal_uci = self._encode(board.fen(), move_history_uci, board)
        dist = self._predict_batch(
            self.model,
            self.meta,
            [{"rm": rm, "fen_tok": fen_tok, "mask": mask, "legal_uci": legal_uci, "rating": float(self_elo), "clock_time": float(clock_sec)}],
            device=self.device,
        )[0]
        ply_1 = len(move_history_uci) + 1
        if self.use_opening_book and ply_1 <= self.book_max_ply:
            dist = _apply_opening_book(dist, self.book, board, self.book_alpha)
        return dist, None

    def probs(self, *args, **kwargs) -> dict[str, float]:
        return self.probs_and_wdl(*args, **kwargs)[0]
