#!/usr/bin/env bash
set -euo pipefail

python --version
pip install -q torch --index-url https://download.pytorch.org/whl/cpu
pip install -q numpy python-chess huggingface-hub

cd /work

echo "=== CROSS-OS DECODE 1: MAIA3-5M 2-SIDED FP64 (AC+GRU) ==="
python chess_babel.py decode --pgn results/demo_v2_maia3_2sided.pgn --gru --model maia3-5m --elo 1250 --codec ac --key stage1-v2-key

echo "=== CROSS-OS DECODE 2: MAIA3-5M 1-SIDED WHITE FP64 (AC+GRU, 2 games) ==="
python chess_babel.py decode --pgn results/demo_v2_maia3_white.pgn --gru --model maia3-5m --elo 1900 --side white --codec ac --key stage1-v2-key

echo "=== CROSS-OS DECODE 3: CHESSMIMIC 1900_2000+BOOK FP64 (iMEC+GRU) ==="
python chess_babel.py decode --pgn results/demo_v2_cm_crossos_v2.pgn --gru --model chessmimic --band 1900_2000 --elo 1950 --book --codec imec --k-bits 8 --window 1 --key stage1-cross-os-key

echo "=== CROSS-OS FP32 vs FP64 DIGEST CHECK ==="
python - <<'PY'
import sys, chess, torch
sys.path.insert(0, "src")
from policies import Maia3Policy, ChessMimicPolicy, configure_determinism
from quantize import quantize_probs, weights_digest

configure_determinism(1)
b = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R b KQkq - 0 5")
print("linux torch:", torch.__version__)
print("maia3 fp32 th=1:", weights_digest(*quantize_probs(Maia3Policy("maia3-5m", dtype="fp32").probs(b, [], [], 1250, 1250, 142.0)))[:16])
print("maia3 fp64 th=1:", weights_digest(*quantize_probs(Maia3Policy("maia3-5m", dtype="fp64").probs(b, [], [], 1250, 1250, 142.0)))[:16])
print("cm    fp32 th=1:", weights_digest(*quantize_probs(ChessMimicPolicy("1200_1300", dtype="fp32", use_opening_book=False).probs(b, [], [], 1250, 1250, 142.0)))[:16])
print("cm    fp64 th=1:", weights_digest(*quantize_probs(ChessMimicPolicy("1200_1300", dtype="fp64", use_opening_book=False).probs(b, [], [], 1250, 1250, 142.0)))[:16])
PY
