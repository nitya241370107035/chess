"""Pure-PyTorch loader and batched CPU inference for ChessMimic (PatzerModel).

Avoids Lightning/wandb/torchmetrics and avoids building the C++ chessmimic_core
extension on Windows by reusing Training/tokenizer.py (verified identical token
vocabulary and action ordering to cpp_src/bindings/chessmimic_core.cpp).
"""

from __future__ import annotations

import gzip
import json
import math
import pickle
import sys
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TRAINING_DIR = Path(__file__).resolve().parent.parent / "third_party" / "1e4_ai" / "Training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import tokenizer as cm_tok  # noqa: E402


class MlpBlock(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.layer_norm = nn.LayerNorm(input_size)
        self.split1_linear = nn.Linear(input_size, hidden_size, bias=False)
        self.split2_linear = nn.Linear(input_size, hidden_size, bias=False)
        self.activation = nn.SiLU()
        self.join_linear = nn.Linear(hidden_size, output_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)
        return self.join_linear(self.activation(self.split1_linear(x)) * self.split2_linear(x))


class AttentionBlock(nn.Module):
    def __init__(self, input_size: int, num_heads: int):
        super().__init__()
        self.layer_norm = nn.LayerNorm(input_size)
        self.self_attention = nn.MultiheadAttention(embed_dim=input_size, num_heads=num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)
        return self.self_attention(query=x, key=x, value=x, need_weights=False)[0]


class PatzerModel(nn.Module):
    def __init__(
        self,
        recent_moves_sequence_length: int = 12,
        recent_moves_vocab_size: int = cm_tok.NUM_ACTIONS,
        board_sequence_length: int = cm_tok.SEQUENCE_LENGTH,
        board_input_vocab_size: int = cm_tok.INPUT_VOCAB_SIZE,
        embedding_dim: int = 256,
        widening_factor: int = 4,
        num_layers: int = 8,
        num_heads: int = 8,
        output_vocab_size: int = cm_tok.NUM_ACTIONS,
    ):
        super().__init__()
        self.board_embedding = nn.Embedding(board_input_vocab_size, embedding_dim)
        self.rating_embedding = nn.Linear(1, embedding_dim)
        self.clock_time_embedding = nn.Linear(1, embedding_dim)
        self.recent_moves_embedding = nn.Embedding(recent_moves_vocab_size, embedding_dim)
        self.learned_positional_encoding = nn.Parameter(
            torch.randn(recent_moves_sequence_length + board_sequence_length + 2, embedding_dim)
        )
        hidden_size = embedding_dim * widening_factor
        self.mlp_blocks = nn.ModuleList([MlpBlock(embedding_dim, hidden_size, embedding_dim) for _ in range(num_layers)])
        self._attention_blocks = nn.ModuleList([AttentionBlock(embedding_dim, num_heads) for _ in range(num_layers)])
        self.layer_norm = nn.LayerNorm(embedding_dim)
        self.output_layer = nn.Linear(embedding_dim, output_vocab_size)

    def forward(
        self,
        recent_moves: torch.Tensor,
        board: torch.Tensor,
        scaled_rating: torch.Tensor,
        scaled_log_time: torch.Tensor,
    ) -> torch.Tensor:
        rm = self.recent_moves_embedding(recent_moves)
        bd = self.board_embedding(board)
        rt = self.rating_embedding(scaled_rating.unsqueeze(1)).unsqueeze(1)
        ct = self.clock_time_embedding(scaled_log_time.unsqueeze(1)).unsqueeze(1)
        x = torch.cat([rm, rt, ct, bd], dim=1) + self.learned_positional_encoding
        for mlp_block, attention_block in zip(self.mlp_blocks, self._attention_blocks):
            x = x + attention_block(x)
            x = x + mlp_block(x)
        x = self.output_layer(self.layer_norm(x))
        return x[:, -1, :]


def load_common_moves(model_dir: Path) -> dict[str, dict[str, int]]:
    """Load per-band ChessMimic common_moves.{txt,jsonl}(.gz) keyed by FEN.

    Handles both plain-FEN keys (`common_moves.txt(.gz)`) and JSON `[history, fen]`
    keys (`common_moves.jsonl.gz` used by 1500_1600 / 1700_1800), matching
    1e4_ai/backend/common_moves_db.py.
    """
    table: dict[str, dict[str, int]] = {}
    candidates = [
        model_dir / "common_moves.txt.gz",
        model_dir / "common_moves.txt",
        model_dir / "common_moves.jsonl.gz",
        model_dir / "common_moves.jsonl",
    ]
    path = next((p for p in candidates if p.exists() and p.stat().st_size > 1000), None)
    if path is None:
        return table
    opener = (lambda: gzip.open(path, "rt", encoding="utf-8")) if path.suffix == ".gz" else (lambda: open(path, "r", encoding="utf-8"))
    with opener() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            key = obj["fen"]
            moves = obj["moves"]
            if key.startswith("["):
                fixed_key = "[[]," + key[2:] if key.startswith("[,") else key
                try:
                    parsed = json.loads(fixed_key)
                    if isinstance(parsed, list) and len(parsed) == 2:
                        fen_only = parsed[1]
                        dst = table.setdefault(fen_only, {})
                        for mv, cnt in moves.items():
                            dst[mv] = dst.get(mv, 0) + int(cnt)
                        continue
                except json.JSONDecodeError:
                    pass
            table[key] = moves
    return table


def _clean_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned = {}
    for k, v in raw_sd.items():
        if k.startswith("model.model."):
            k = k[len("model.model."):]
        elif k.startswith("model."):
            k = k[len("model."):]
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod."):]
        cleaned[k] = v
    return cleaned


def load_chessmimic(model_dir: Path, device: str = "cpu", dtype: str = "fp32") -> tuple[PatzerModel, dict[str, float], dict[str, dict[str, int]]]:
    ckpt_path = model_dir / "model.ckpt"
    scalers_path = model_dir / "scalers.pkl"
    with open(scalers_path, "rb") as f:
        scalers = pickle.load(f)
    meta = {
        "rating_mean": float(scalers["rating"]["mean"]),
        "rating_std": float(scalers["rating"]["std"]),
        "log_time_mean": float(scalers["log_time"]["mean"]),
        "log_time_std": float(scalers["log_time"]["std"]),
    }

    # Note: recent_moves_vocab_size matches MoveTrainer.py (NUM_ACTIONS), while PAD_TOKEN=32
    # is used for padding (same as chessmimic_core.cpp).
    model = PatzerModel()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(_clean_state_dict(sd), strict=True)
    if dtype == "fp64":
        model = model.double()
    model.to(device)
    model.eval()

    common_moves = load_common_moves(model_dir)
    return model, meta, common_moves


def encode_position(fen: str, recent_uci: list[str], board: chess.Board) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    rm_idx = [cm_tok.MOVE_TO_ACTION[m] for m in recent_uci[-12:] if m in cm_tok.MOVE_TO_ACTION]
    if len(rm_idx) < 12:
        rm_idx = [cm_tok.PAD_TOKEN] * (12 - len(rm_idx)) + rm_idx
    rm_arr = np.asarray(rm_idx, dtype=np.int64)
    fen_arr = cm_tok.tokenize(fen).astype(np.int64)
    mask = np.zeros(cm_tok.NUM_ACTIONS, dtype=bool)
    legal_uci: list[str] = []
    for mv in board.legal_moves:
        u = mv.uci()
        if u in cm_tok.MOVE_TO_ACTION:
            mask[cm_tok.MOVE_TO_ACTION[u]] = True
            legal_uci.append(u)
    return rm_arr, fen_arr, mask, legal_uci


@torch.no_grad()
def predict_batch(
    model: PatzerModel,
    meta: dict[str, float],
    items: list[dict],
    device: str = "cpu",
) -> list[dict[str, float]]:
    """Run batched forward pass. Each item needs: fen, recent_uci, board, rating, clock_time."""
    p_dtype = next(model.parameters()).dtype
    rm_b = torch.from_numpy(np.stack([it["rm"] for it in items])).to(device)
    fen_b = torch.from_numpy(np.stack([it["fen_tok"] for it in items])).to(device)
    rat_b = torch.tensor(
        [(it["rating"] - meta["rating_mean"]) / meta["rating_std"] for it in items],
        dtype=p_dtype,
        device=device,
    )
    clk_b = torch.tensor(
        [(math.log(1.0 + max(0.0, it["clock_time"])) - meta["log_time_mean"]) / meta["log_time_std"] for it in items],
        dtype=p_dtype,
        device=device,
    )
    mask_b = torch.from_numpy(np.stack([it["mask"] for it in items])).to(device)
    logits = model(rm_b, fen_b, rat_b, clk_b)
    logits = logits.double() if p_dtype == torch.float64 else logits.float()
    logits = logits.masked_fill(~mask_b, float("-inf"))
    probs = F.softmax(logits, dim=-1).cpu().numpy()

    out: list[dict[str, float]] = []
    for i, it in enumerate(items):
        row = probs[i]
        out.append({u: float(row[cm_tok.MOVE_TO_ACTION[u]]) for u in it["legal_uci"]})
    return out
