# Honest Weak Spots & Detailed Roadmap

This document exists so anyone reading this repository (collaborators, reviewers, or friends) gets the **unfiltered truth**: what is strong, what can still break or get rejected in peer review, and the exact step-by-step plan from here to a finished paper.

---

## 1. Current Status Snapshot

| Stage | Status | Summary |
| --- | --- | --- |
| **Stage 0: Kill-Switch Pilot** | **DONE** | 1,000 leak-free `2026-11` games (500 `1200_1300` vs 500 `1900_2000`), 61,749 pre-30s plies. Confirmed `+0.20–0.22 b/ply` entropy drop (`z=25.6–29.7`), **canceled by `+6.0` plies longer games at 1900** (`Δfull_proj = +2.1 to +3.7 b/game`, statistical tie `z=0.52–0.94`). |
| **Stage 1: Deterministic Codec (`chess_babel` v2)** | **DONE & CROSS-OS VERIFIED** | `T = 2²⁴` integer quantization, RFC 8439 ChaCha20, AC (`0.999×H`) & exact-marginal iMEC (`0.81–0.84×H`, `D_KL=0`), Zala GRU lexical plug-in, natural endings + resignation + spillover, 1-sided mode, integer `[%clk]`. `1,000/1,000` round-trips pass; **bit-exact Windows 11 MSVC ↔ Linux Docker glibc decode verified in FP64** (FP32 failed across OSes!). |
| **Stage 2: Matched 6-Band Corpus (`300/band`)** | **IN PROGRESS (12/30 stego shards + real done)** | Done: `real_human` (`1,800/1,800`, `2026-10`), `uniform` (`1,800/1,800`, refreshed with `max_plies=500` & matched TCs, `0` cutoffs), `stockfish_ac` (`1,800/1,800`, stateless TT-cleared). **Remaining:** `maia3_ac`, `maia3_imec`, `chessmimic_book_imec`, Zala GRU lexical slice, `build_manifest.py`. |
| **Stage 3: 3-Tier Adversarial Detector Suite** | **NOT STARTED** | Blocked until Stage 2 neural shards complete. |
| **Stage 4: Paper & Zenodo Artifact** | **NOT STARTED** | 8-page manuscript (`ACM IH&MMSec` / security workshop / `arXiv`). |

---

## 2. Brutally Honest Weak Spots (Peer-Review Risks)

Do **not** hide these — every single one is a place a sharp reviewer will poke:

### Weak Spot 1 — We do NOT yet know if Maia-3 / ChessMimic games actually look human
- **What we know:** `iMEC` gives `D_KL(P_θ || P_stego) = 0` against the **AI policy** (`Maia-3` / `ChessMimic`), NOT against **real humans**.
- **What we don't know:** Real humans hold multi-move plans, get tilted, follow opening repertoires, drift differently in endgames, and resign on human cues. Until Stage 3 runs real detectors on `maia3_ac`, `maia3_imec`, and `chessmimic_book_imec`, **stealth is unproven.**
- **Mitigation:** Never claim "undetectable." Even if Tier 2 XGBoost hits `AUC = 0.85–0.95`, documenting *exactly where* SOTA human chess models leak under `D_KL = 0` coupling is a strong, publishable finding.

### Weak Spot 2 — `300 games/band` is only a validation pilot (too small for final camera-ready)
- At `n = 300` real vs `300` stego per band, 5-fold CV ROC-AUC has roughly `±0.03–0.05` uncertainty, and a **Tier 3 sequence Transformer/CNN** can easily overfit on only 600 games/band.
- **Mitigation:** Finish `300/band` first to debug Stage 3 end-to-end and inspect signal/failure modes. For the final paper, scale to **`1,000 games/band`** (`6,000` real + `30,000` stego) — and also train pooled cross-band models conditioned on Elo alongside per-band models.

### Weak Spot 3 — Narrow 44-minute UTC window in Stage 2 `real_human` (`2026.10.01T00:00:01–00:43:57`)
- Streaming at ~24–26 KB/s forced us to sample all 1,800 games from one 44-minute slice on Oct 1, 2026, introducing mild timezone bias (Americas evening / Asia morning).
- **Mitigation:** Acceptable for the `300/band` pipeline run. When scaling to `1,000/band` for the final paper, sample across multiple UTC hours/days (or multiple post-`2026-04` months, e.g. `2026-08`–`2026-10`).

### Weak Spot 4 — Synthetic `[%clk]` think-times & asymmetric resignation heuristic
- `simulate_think_time()` is a heuristic, not a learned human think-time model. We fixed the `time_control` distribution mismatch in `generate_corpus.py` (`match_tc=True`, matching real `top_tcs` per band), **but think-time deltas are still synthetic.**
- Resignation also differs slightly between models: `Maia-3` uses its neural WDL head (`+ material` backup), `Stockfish` uses a logistic centipawn proxy, and `ChessMimic` uses calibrated `material_deficit` only (no value checkpoint pulled).
- **Mitigation:** Stage 3 **primary detectors MUST be move-only** (no `time_control`, no `[%clk]`). Add a mandatory **"move-only, excluding final/termination ply"** ablation so reviewers cannot argue the detector merely memorized the resignation rule. Note clock side-channels explicitly as a limitation.

### Weak Spot 5 — `stockfish_ac` baseline quirks (from completed 1,800 games)
- **`max_plies=220` cap (legacy setting used for `stockfish_ac` only):** `1.7–4.7%` (`5–14 / 300` per band) of `stockfish_ac` games hit `220` plies (real humans: `0%`). We already fixed this to `max_plies=500` for `uniform` (`0 / 1,800` hits!) and all upcoming neural shards (`maia3_ac`, `maia3_imec`, `chessmimic_book_imec`, lexical). Refreshing `stockfish_ac` at `max_plies=500` + `match_tc=True` takes ~50 min and is optional for final camera-ready cleanliness.
- **No opening book in `stockfish_ac`:** At `nodes=1500` softmax (`temp_cp=28–60`), Stockfish plays flat openings (`1.e4` only `12–16%`, `A00` `25–36%` vs humans `1.e4=59–64%`). That represents classic bookless engine-stego; a book-assisted `stockfish_book_ac` (~40 min) is a nice optional ablation later.
- **Legacy `180+2` TCs in `stockfish_ac`:** Same note — optional ~50 min refresh brings it to exact `match_tc=True` parity with `uniform` and the neural shards.

### Weak Spot 6 — 2-sided self-play only, `maia3-5m` only, no GPU, x86_64 only
- Stage 2 currently embeds bits on **both** sides (White & Black). Real covert games often embed on **1 side only** (using `--side white|black`, already implemented and cross-OS verified in Stage 1). Adding a 1-sided evaluation slice in Stage 3 makes the paper much stronger.
- Only `maia3-5m` (`55.4%` top-1) is tested so far (`maia3-23m` / `79m` untested due to CPU budget).
- Cross-OS `FP64` determinism is verified on `x86_64` Windows 11 MSVC ↔ `x86_64` Linux Docker glibc; `ARM64` (Apple Silicon / Android) is **untested**.
- **Venue realism:** Strong fit for **ACM IH&MMSec**, **IEEE S&P / CCS Workshops**, or **arXiv**. Main-track S&P/NeurIPS typically expects `5k–10k+` games/band, stronger neural wardens, larger human models (`23M/79M`), 1-sided experiments, and learned clock/resignation models.

### Weak Spot 7 — Codec efficiency caveat (`AC` vs `iMEC`)
- Under ChaCha20 encryption, `AC` achieves `0.999× H` (`0.12s` / 128 B, empirical `D_KL = 0.00037` bits over `N=10,000`), while `iMEC (k=8, w=1)` achieves `0.819× H` (`0.34s`, `D_KL = 0.00046`). Do not pretend `iMEC` is automatically "better" on finite games — measure both head-to-head in Stage 3!

---

## 3. Detailed Step-by-Step Roadmap (Exact Next Actions)

### Step A — Finish Stage 2 (`300/band`, ~3.5–4 hr remaining on CPU)
All commands run from the repo root. Shards write `.done.json` atomically, so **if anything stops or sleeps, re-running the exact same command resumes where it left off.**

> **RAM tip (16 GB laptop):** Check free RAM before launching! Each `maia3-5m` FP64 worker uses ~0.3–0.4 GB (`--workers 4` safe with `>=4 GB` free). Each `ChessMimic` FP64 worker + `common_moves` table uses ~0.7–0.8 GB (`--workers 3` safe with `>=4 GB` free; close Docker Desktop when idle).

```powershell
# 1. Maia-3 5M FP64 + AC (1,800 games, ~70 min on i7-1355U w/ 4 workers)
.\.venv\Scripts\python.exe -u stage2\generate_corpus.py --methods maia3_ac --per-band 300 --workers 4 --max-plies 500 --verify-pgn-sample 5

# 2. Maia-3 5M FP64 + iMEC(k=8, w=1) (1,800 games, ~75–85 min)
.\.venv\Scripts\python.exe -u stage2\generate_corpus.py --methods maia3_imec --per-band 300 --workers 4 --max-plies 500 --k-bits 8 --window 1 --verify-pgn-sample 5

# 3. ChessMimic per-band FP64 + empirical opening book + iMEC(k=8, w=1) (1,800 games, ~90 min solo w/ 3 workers)
.\.venv\Scripts\python.exe -u stage2\generate_corpus.py --methods chessmimic_book_imec --per-band 300 --workers 3 --max-plies 500 --k-bits 8 --window 1 --verify-pgn-sample 5

# 4. Zala GRU lexical capacity slice (100 unseen English sentences from heldout.txt, ~12–15 min)
#    Set $env:CHESSBABEL_GRU_SBN and pass --heldout if not at default path.
.\.venv\Scripts\python.exe -u stage2\generate_lexical_slice.py --bands 1100_1200,1900_2000 --messages-per-band 50

# 5. Merge all shards into data/stage2/dataset.jsonl and write data/stage2/MANIFEST.json
.\.venv\Scripts\python.exe -u stage2\build_manifest.py

# Optional (~50 min): refresh stockfish_ac at max_plies=500 + matched TCs for 100% uniform protocol
.\.venv\Scripts\python.exe -u stage2\generate_corpus.py --methods stockfish_ac --per-band 300 --workers 4 --max-plies 500 --verify-pgn-sample 10 --overwrite
```

**Hard Exit Gate for Stage 2 (`300/band`):**
- `MANIFEST.json` reports `decode_verified_pct == 100.0` across all `10,800+` main games (+ lexical slice).
- Every `.done.json` reports `recheck = 5/5` (or `10/10`).
- `max_plies == 0` (or `<0.5%`) on all neural shards.
- **Stop & review Stage 2 summary before touching Stage 3 or scaling to `1,000/band`!**

---

### Step B — Stage 3: 3-Tier Adversarial Detector Suite (~1–2 weeks dev + CPU eval)
First install ML dependencies into `.venv`:
```powershell
.\.venv\Scripts\pip.exe install scikit-learn xgboost pandas pyarrow
```

For each rating band (`1100_1200` .. `2100_2200`) and each method (`uniform`, `stockfish_ac`, `maia3_ac`, `maia3_imec`, `chessmimic_book_imec`), run **5-fold cross-validation** on balanced `real_human` vs `stego`:

1. **Tier 1 — Classical Statistical Warden:**
   - Two-sample KS and chi-square tests on game length, Stockfish depth-12 / fixed-nodes ACPL, blunder rate (`>200 cp` drop), capture rate, check rate, castling ply, `1.e4`/`1.d4` rate, opening ECO distribution.
2. **Tier 2 — Feature-Engineered ML Warden (XGBoost):**
   - Game-level stats (mean, std, skew, quantiles, opening/middlegame/endgame phase splits) of:
     - Stockfish centipawn loss + top-1/top-3 engine agreement
     - **Cross-model surprisal (critical!):** score `Maia-3` stego games using `ChessMimic`, and `ChessMimic` stego games using `Maia-3` (avoids self-evaluation blindness!)
     - Move-entropy trajectory & phase transitions
   - **Mandatory ablation:** Run **both** (a) full move+termination features and (b) **move-only, excluding final/termination ply & all clock/TC features**.
3. **Tier 3 — Deep Sequence Warden (1D-CNN / lightweight Transformer):**
   - Input per ply: `(move_rank, log_prob, eval_delta, legal_move_count, ply_number)` — again **strictly move-only**.
   - Train pooled across bands (conditioned on Elo) if `n=300/band` is too small for standalone per-band neural models.
4. **Multi-Game Aggregation Curve (Killer Security Metric):**
   - Log-likelihood ratio over `k ∈ {1, 3, 5, 10, 25, 50}` consecutive games.
   - Report **total covert bits transmitted before hitting 90% TPR @ 1% FPR** per method and rating band.

---

### Step C — Optional Final Scale-Up (Before Camera-Ready Paper)
If Stage 3 results at `300/band` are compelling:
1. Sample **`1,000 games/band`** real Lichess games across **multiple UTC hours/days** (`>= 2026-05`).
2. Scale all 5 stego methods to `1,000/band` (`~11–13 hr` overnight on CPU, resumable).
3. Add a **1-sided stealth slice** (`--side white` on `1100_1200` and `1900_2000`) + optional `stockfish_book_ac` & `maia3-23m` checks.
4. Re-run Stage 3 on the full `6,000` real + `30,000` stego corpus.

---

### Step D — Stage 4: Paper & Reproducible Release
- **Working title:** *"Hiding in Plain Blunder: The Rating–Capacity–Detectability Frontier of Human-Like Chess Steganography"*
- **Target venues:** ACM IH&MMSec, IEEE S&P / CCS Workshops, arXiv preprint.
- **5 Core Visuals:**
  1. **Fig. 1:** Rating (`1100 → 2100`) vs bits/ply & total bits/game (showing the rating–length cancellation!).
  2. **Fig. 2:** Pareto frontier — raw bits/ply vs strongest Warden ROC-AUC across all 5 methods × 6 bands.
  3. **Fig. 3:** Multi-game detection curve — total covert bytes before 90% TPR @ 1% FPR.
  4. **Table 1:** Lexical capacity vs Zala's Rubik's Cube work (explicitly noting Zala's `main.tex` Table II used the legacy letter-table model; our slice uses `gru-256-mixed.sbn`).
  5. **Table 2:** Detector failure forensics — feature importances showing *why* SOTA human models leak.
- **Release checklist:** Pin all commit hashes, checkpoint SHA-256s, Lichess dump URLs + filtered game IDs, seeds, and byte-exact reproduction script (without redistributing ChessMimic weights).
