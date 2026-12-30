# Models, Weights, Data Sources & Setup Guide

Everything in this repository avoids committing large binary weights, third-party repos, or raw Lichess game dumps. Use this guide to download the **exact pinned versions** and verify SHA-256 hashes before running anything.

> **Important ethics & licensing note:**
> - All experiments are **100% offline** on public Lichess PGN archives (never run bots on live rated accounts).
> - **ChessMimic (`thomasj02/1e4_ai`) is source-available non-commercial.** Do **not** redistribute its model checkpoints — download them directly from the upstream repo and reference them by hash.

---

## 1. Model Weights & Repositories

### A. Maia-3 (Human Chess Policy — Unified Model)
- **Paper:** Chessformer, ICLR 2026 (`arXiv:2605.19091`)
- **GitHub repo:** https://github.com/CSSLab/maia3
- **Pinned commit used:** `1e13597c42d4858b7cfd7cfdae01e297263364b2`
- **Training cutoff (leak-free hygiene):** Lichess Blitz games **`2023-01` through `2025-07`**.
- **License:** See `LICENSE` inside `CSSLab/maia3`.
- **Hugging Face weights (`maia3-5m`, primary model used so far):**
  - HF repo ID: `UofTCSSLab/Maia3-5M` (https://huggingface.co/UofTCSSLab/Maia3-5M)
  - Cached snapshot used: `b6559de2398d7140b985f28fd2c19fb5e47ddabe`
  - File: `maia3-5m.pt`
  - SHA-256: `ba14208b2992d85502f5fb501934abf6aaaeb355e9f3fdf90e326911f562524f`
  - Reported top-1 accuracy: `55.4%` (`maia3-23m`: `56.6%`, `maia3-79m`: `57.1%` — optional future ablations via `maia3-cache`).

```powershell
# Clone into third_party/maia3 and install editable
git clone https://github.com/CSSLab/maia3.git third_party/maia3
git -C third_party/maia3 checkout 1e13597c42d4858b7cfd7cfdae01e297263364b2
.\.venv\Scripts\pip.exe install --no-deps -e third_party/maia3

# Download & cache Maia-3 5M weights (auto-downloaded by maia3 on first run or via CLI)
.\.venv\Scripts\maia3-cache.exe --model maia3-5m
```

---

### B. ChessMimic (Human Chess Policy — Per-100-Elo Specialized Models + Opening Books)
- **Paper:** `arXiv:2606.04473` (June 2026)
- **GitHub repo (uses Git LFS for weights):** https://github.com/thomasj02/1e4_ai
- **Pinned commit used:** `8fcca2319e828b9d14b8def5c3ee9bc8bf1e3f12`
- **Training/val/test cutoff (leak-free hygiene):**
  - Train: `2024-09` through `2025-08`
  - Validation: `2025-09`
  - Test: **`2026-04`** (this is why we do **not** use `2025-08` dumps — only `>= 2026-05`!)
- **Pure-PyTorch loader:** `scripts/chessmimic_pure.py` reuses `Training/tokenizer.py` directly, so you do **not** need to compile the C++ `chessmimic_core` extension on Windows.
- **License:** Source-available **non-commercial**. Do not re-upload weights.

**Checkpoints pulled (113,506,337 bytes each, `PatzerModel`):**

| Band Directory (`third_party/1e4_ai/backend/models/move_model/`) | Used In | `model.ckpt` SHA-256 | Opening Book (`common_moves.*`) |
| --- | --- | --- | --- |
| `1100_1200_brier` | Stage 2 | `0b813ed9087f3f5a39b5fde4c43839fd81dad82349335d3b1b25248111edd703` | `common_moves.txt.gz` (184,452 FENs) |
| `1200_1300_brier` | Stage 0 & Stage 1 | `51c8bb52402f393faa7120ae3ff7b4ee1f709f604db4c62b502b75e2bdf9611b` | `common_moves.txt.gz` |
| `1300_1400_brier` | Stage 2 | `35717a8f22e4eb358c7d0e35c9b8db947c86f3d26c5250f2da19ed3acb8c6d0f` | `common_moves.txt.gz` (297,214 FENs) |
| `1500_1600_brier` | Stage 2 | `9b14dd80c9a85641fc25e99a335ae572871fc2c7e6ae692e68999998350a63d8` | `common_moves.jsonl.gz` (398,440 entries, LFS) |
| `1700_1800_brier` | Stage 2 | `2721e107237e90305360b590e63ef8a2bf8dccbcc568afafade221064d7fb2a1` | `common_moves.jsonl.gz` (431,896 entries, LFS) |
| `1900_2000_brier` | Stage 0, 1 & 2 | `5bad6bf15639a5a1fbb60a2629033666694913241086aa26e4e76d2ce5bfa8d1` | `common_moves.txt` (342,130 FENs) |
| `2100_2200_brier` | Stage 2 | `38bd5b8c83864493fffa82ab27c402462b2abdfd3162e5c9b58bc2759c327063` | `common_moves.txt` (165,383 FENs) |

*(The other band folders `1000_1100`, `1400_1500`, `1600_1700`, `1800_1900`, `2000_2100`, `2200_3500` are 134-byte Git LFS pointer stubs not pulled yet.)*

```powershell
# Clone without pulling all LFS files at once (requires git-lfs)
$env:GIT_LFS_SKIP_SMUDGE="1"
git clone https://github.com/thomasj02/1e4_ai.git third_party/1e4_ai
git -C third_party/1e4_ai checkout 8fcca2319e828b9d14b8def5c3ee9bc8bf1e3f12

# Pull ONLY the needed checkpoints + opening books
git -C third_party/1e4_ai lfs pull --include="\
backend/models/move_model/1100_1200_brier/*,\
backend/models/move_model/1200_1300_brier/*,\
backend/models/move_model/1300_1400_brier/*,\
backend/models/move_model/1500_1600_brier/*,\
backend/models/move_model/1700_1800_brier/*,\
backend/models/move_model/1900_2000_brier/*,\
backend/models/move_model/2100_2200_brier/*"
```

---

### C. Stockfish 19 (Engine Baseline + Future Stage 3 ACPL Evaluation)
- **Official repo / releases:** https://github.com/official-stockfish/Stockfish/releases (or https://stockfishchess.org/download/)
- **Exact binary used:** `Stockfish 19` universal x86-64 (`stockfish-windows-x86-64-universal.exe`, `103,046,300` bytes).
- **Local path expected by `stage2/stockfish_policy.py`:** `third_party/stockfish/stockfish/stockfish-windows-x86-64-universal.exe` (auto-discovered via `rglob("stockfish*.exe")` on Windows or `rglob("stockfish*")` on Linux).
- **Determinism requirement:** `stage2/stockfish_policy.py` configures `Threads=1` and passes `game=object()` (sending `ucinewgame` per position) so fixed-node MultiPV evaluations are stateless and reproducible on decode.

---

### D. Optional Lexical Front-End — Zala's Integer 256-unit GRU (`gru.sbn`)
- **Purpose:** Optional English text compressor (~1.78 bits/char) used **only** for the secondary Lexical Capacity comparison against Zala's Rubik's Cube work (`ScramblesOfBabel`). Primary stego benchmarks use uniform encrypted ChaCha20 bits.
- **Format:** `SBN1` integer GRU (Q12 state, int8 weights, 4096-entry LUTs), `332,174` bytes raw.
- **Verified SHA-256:** `2b9a26f5679242190b4bcd1f53f4f1a8645b2d9e97493ddfffd0f20f92fd89e9` (`gru-256-mixed.sbn` in `ScramblesOfBabel`).
- **Environment override:** Set `CHESSBABEL_GRU_SBN` to your local path to `gru.sbn` (default in `src/zala_gru.py` points to `d:\ScramblesOfBabel\engine\src\gru.sbn`).
- **Held-out English lines:** Pass `--heldout /path/to/heldout.txt` to `stage2/generate_lexical_slice.py` (21,523 eligible 15–100 char printable ASCII lines in `ScramblesOfBabel/paper/data/heldout.txt`).

---

## 2. Public Datasets (Leak-Free Lichess Archives & ECO Tables)

| Dataset | Exact Source URL | Used In | Sample Size / Notes | Output SHA-256 |
| --- | --- | --- | --- | --- |
| Lichess Blitz `2026-11` | https://database.lichess.org/standard/lichess_db_standard_rated_2026-11.pgn.zst | Stage 0 pilot | 1,000 games (500 `1200_1300` + 500 `1900_2000`, `stride=5`, scanned 160,567, UTC `2026.11.01T00:00:05..02:12:32`) | `b87010d21e9fbb05217b87f82971547d210b130d6cce3545d9a5e96a0b738d94` |
| Lichess Blitz `2026-10` | https://database.lichess.org/standard/lichess_db_standard_rated_2026-10.pgn.zst | Stage 2 `real_human` | 1,800 games (300 × 6 bands: `1100_1200`..`2100_2200`, Normal termination, no BOT, `>=20` plies, UTC `2026.10.01T00:00:01..00:43:57`) | `208c2e388dc92a281f6e513949f8408f803ebdcbf0bdf3ec994425b71cde2513` |
| Lichess ECO Openings (`a.tsv`–`e.tsv`) | https://github.com/lichess-org/chess-openings | Stage 2 opening labels | **Committed directly** in `data/eco/` (3,865 positions) | See repo files |

> **Why `2026-10` and `2026-11`?** Both are strictly after Maia-3's training cutoff (`2025-07`) **and** ChessMimic's train/val/test window (`2024-09`–`2026-04`), guaranteeing **0% data leakage**. Stage 0 (`2026-11`) and Stage 2 (`2026-10`) are also completely disjoint from each other.

**Regenerating the raw real-game JSONLs (streamed directly — no 30 GB disk download needed):**
```powershell
# Stage 0 pilot games (2026-11)
.\.venv\Scripts\python.exe scripts\sample_lichess.py --month 2026-11 --per-band 500

# Stage 2 6-band real human games (2026-10)
.\.venv\Scripts\python.exe -u stage2\sample_real_6band.py --month 2026-10 --per-band 300 --skip-first 0 --stride 1 --band-strides "1100_1200=1,1300_1400=2,1500_1600=3,1700_1800=3,1900_2000=2,2100_2200=1" --max-scanned 3000000
```

*(Note: `sample_real_6band.py` uses `curl.exe` on Windows for buffered HTTP streaming. On Linux/macOS replace `curl.exe` with `curl` if needed.)*

---

## 3. Quick Environment Setup (From Scratch)

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip.exe install numpy==2.4.6 python-chess==1.999 zstandard==0.26.0 huggingface-hub==2.8.0 tqdm==4.70.2
```

Verify everything works cross-OS (optional, requires Docker Desktop):
```powershell
docker run --rm `
  -v "${PWD}:/work" `
  -v "PATH_TO_GRU_SBN:/gru.sbn:ro" `
  -v "$HOME\.cache\huggingface:/root/.cache/huggingface" `
  -e CHESSBABEL_GRU_SBN=/gru.sbn `
  python:3.12-slim bash -lc "tr -d '\r' < /work/scripts/cross_os_check.sh > /tmp/check.sh && bash /tmp/check.sh"
```
