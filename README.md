# ChessBabel — Human-Like Chess Move-Trajectory Steganography

An honest, leak-free, reproducible research project measuring:

> **How much covert information can human-like chess carry across skill ratings, and how reliably can an empirical detector separate steganographic games from real Lichess players at the same rating?**

If you are new to this repo, read these three files in order:
1. **This `README.md`** — what the project is, what we already proved, and how the repo is laid out.
2. **[MODELS_AND_DATA.md](MODELS_AND_DATA.md)** — exact download links, commit hashes, SHA-256 checksums, licenses, and setup steps for every model weight & Lichess archive.
3. **[ROADMAP.md](ROADMAP.md)** — brutally honest weak spots / peer-review risks and the exact step-by-step plan from here to the paper.

---

## Core Concept (Plain English)

- Instead of encoding secrets in Rubik's Cube scrambles (like Zala's `ScramblesOfBabel`), we hide encrypted bytes in **which legal chess move is played at each turn**.
- At every ply, an AI model of human chess (`Maia-3` or `ChessMimic`) predicts a probability distribution over legal moves for a target rating (e.g., `1200` vs `1900` Elo).
- Our codec (**Arithmetic Coding** or **iMEC**) picks legal moves matching those exact probabilities while embedding encrypted ChaCha20 bits.
- Because the receiver runs the **exact same deterministic model (`FP64`, `threads=1`, `T = 2²⁴`)**, they replay the game, regenerate the exact same probability table at each move, and recover the exact original secret message — **bit-for-bit, even across Windows and Linux!**
- **What we do NOT claim:**
  - We do **not** solve static reachable-board ranking (Zala's open problem remains open; we study the move-trajectory channel).
  - We do **not** claim "undetectable real-world stealth" — `D_KL = 0` proves indistinguishability from the *AI policy*, **not** from *real humans*. Real stealth will be tested empirically in Stage 3!

---

## Progress So Far

### Stage 0 — Kill-Switch Pilot (`DONE`)
Evaluated **1,000 leak-free `2026-11` Lichess Blitz games** (500 `1200_1300` + 500 `1900_2000`, 61,749 pre-30s plies). Full numbers in [results/stage0_summary.md](results/stage0_summary.md):

| Model | Band | H (b/ply) | CE (b/ply) | Top-1 | Mean Plies (pre-30s / full) | Total H bits/game (pre-30s / full proj.) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `maia3-5m` | `1200_1300` | `2.107` | `2.091` | `52.8%` | `60.7 / 68.9` | `127.8 / 145.1` |
| `maia3-5m` | `1900_2000` | `1.888` | `1.877` | `56.6%` | `62.8 / 74.9` | `118.6 / 141.4` |
| `chessmimic` | `1200_1300` | `2.138` | `2.113` | `52.5%` | `60.7 / 68.9` | `129.7 / 147.3` |
| `chessmimic` | `1900_2000` | `1.937` | `1.906` | `56.3%` | `62.8 / 74.9` | `121.7 / 145.1` |
| `chessmimic_book` | `1200_1300` | `2.097` | `2.107` | `52.5%` | `60.7 / 68.9` | `127.2 / 144.5` |
| `chessmimic_book` | `1900_2000` | `1.901` | `1.886` | `56.7%` | `62.8 / 74.9` | `119.4 / 142.4` |

**Key empirical surprise:** Higher-rated games have lower entropy per move (`ΔH = +0.20–0.22 b/ply` at 1200 vs 1900, `z = 25.6–29.7`), **but 1900 games last `+6.0` plies longer** (`z = -3.07`) — turning total bits/game into a statistical tie (`Δfull_proj = +2.1 to +3.7 bits/game`, `z = 0.52–0.94`). *(Confirmed again across 6 bands in Stage 2: `62.5` plies at `1100_1200` → `74.5` plies at `2100_2200`!)*

---

### Stage 1 — Hardened Deterministic Codec (`DONE & CROSS-OS VERIFIED`)
- **`1,000 / 1,000` random payload round-trips passed, 0 errors** (`AC` 400/400, `iMEC k=8 w=4` 400/400, `iMEC k=12 w=2` 200/200).
- **128 B steady-state efficiency:** `AC = 0.999× H` (`0.12s`), `iMEC(k=8, w=1) = 0.819× H` (`0.34s`), `iMEC(k=12, w=1) = 0.844× H` (`1.84s`).
- **Empirical KL (`N = 10,000`):** `AC = 0.00037` bits (`χ² = 5.23`), `iMEC = 0.00046` bits (`χ² = 6.43`).
- **Zala GRU parity:** `6 / 6` exact match vs `ScramblesOfBabel/src/engine/text.js` (`65 chars → 19 bytes`).
- **Critical cross-OS determinism discovery (Windows 11 MSVC Py3.11 ↔ Linux Docker glibc Py3.12, `torch 2.16.0+cpu`, `threads=1`, `T = 2²⁴`):**
  - `FP32` **FAILED** across OSes (`maia3-5m`: `2668173e92a2d4c1 != f41a18f2b5d31432`; `chessmimic`: `812f4507d39cd19b != a8222a97b5a07789`).
  - **IEEE-754 `FP64` MATCHED bit-for-bit** (`maia3-5m`: `9a790e8bcc09b458`; `chessmimic`: `1a6426b478426691`).
  - All 3 demo PGNs decoded **exact strings + exact `weight_trace_sha256`** across Windows and Linux Docker:
    - [results/demo_v2_maia3_2sided.pgn](results/demo_v2_maia3_2sided.pgn) — `'Meet me at the old bridge tomorrow at 9pm!'` (`60` commit plies, `a1b678d5…`)
    - [results/demo_v2_maia3_white.pgn](results/demo_v2_maia3_white.pgn) — `'meet at 9pm!'` (`2` games, `86` plies / `44` White, `d35a024f…`)
    - [results/demo_v2_cm_crossos_v2.pgn](results/demo_v2_cm_crossos_v2.pgn) — `'Meet me at the old bridge tomorrow at 9pm!'` (`ChessMimic 1900_2000+book+iMEC`, `61` plies, `21000914…`)

---

### Stage 2 — 6-Band Matched Corpus at `300/band` (`IN PROGRESS`)
- **Completed:**
  - `real_human`: **1,800 / 1,800** leak-free `2026-10` Lichess Blitz games (`300 × 6` ChessMimic-aligned bands: `1100_1200` .. `2100_2200`). Metadata in [data/stage2/real_meta.json](data/stage2/real_meta.json) and [data/stage2/real_stats.json](data/stage2/real_stats.json).
  - `uniform` (`chess-steg` baseline): **1,800 / 1,800** verified (`max_plies=500`, matched real blitz `top_tcs`, **`0` `max_plies` hits**, `60/60` re-checks, `4.81–4.85 b/ply`, `1.000×H`).
  - `stockfish_ac` (engine baseline, stateless TT-cleared Stockfish 19): **1,800 / 1,800** verified (`60/60` re-checks, `1.62–2.12 b/ply`, `0.997–1.010×H`; legacy `max_plies=220` / `180+2` TCs noted honestly in [ROADMAP.md](ROADMAP.md)).
- **Quick baseline audit (1100 / 1900):**
  - `real_human`: `62.5 / 69.4` plies, `1.e4 = 64% / 59%`, White castles `81% / 89%`, unique ECOs `78 / 114`.
  - `uniform`: `70.0 / 51.4` plies, `1.e4 = 6% / 4%`, White castles `2% / 2%`, `A00` junk openings `~70%` — trivially detectable.
  - `stockfish_ac`: `88.3 / 81.9` plies, `1.e4 = 12% / 16%`, White castles `54% / 64%`, `A00 = 25–36%` — easily distinguishable on opening habits.
- **Not yet run (next step):** `maia3_ac`, `maia3_imec`, `chessmimic_book_imec`, Zala GRU lexical slice, `build_manifest.py` → see [ROADMAP.md](ROADMAP.md).

---

## Repository Map

```text
chess/
├── chess_babel.py                 # v2 CLI (encode/decode, 1- or 2-sided, natural endings, [MsgNonce])
├── src/
│   ├── quantize.py                # Deterministic T = 2^24 sorted-UCI integer quantization
│   ├── cipher.py                  # Pure-Python RFC 8439 ChaCha20 + framing + PRF
│   ├── stego_codecs.py            # 62-bit integer AC + exact-marginal heap iMEC
│   ├── zala_gru.py                # Optional SBN1 integer 256-unit GRU English compressor
│   ├── policies.py                # Uniform, Maia-3 (FP64/INT8/WDL/book), ChessMimic (FP64/book)
│   └── eco.py                     # Lichess ECO opening lookup (uses data/eco/*.tsv)
├── scripts/
│   ├── sample_lichess.py          # Stage 0 Lichess 2026-11 streaming sampler
│   ├── chessmimic_pure.py         # Pure-PyTorch ChessMimic loader (no C++ build needed)
│   ├── pilot_entropy_gap.py       # Stage 0 entropy / cross-entropy / phase benchmark
│   └── cross_os_check.sh          # Linux Docker cross-OS determinism check
├── stage2/
│   ├── sample_real_6band.py       # Leak-free 6-band sampler (resumable --append + --band-strides)
│   ├── stockfish_policy.py        # Stateless TT-cleared Stockfish 19 MultiPV softmax policy
│   ├── generate_corpus.py         # Resumable 5-method corpus generator (max_plies=500, match_tc)
│   ├── generate_lexical_slice.py  # Held-out English sentences via Zala GRU + Maia-3 AC
│   └── build_manifest.py          # Merges shards -> dataset.jsonl + MANIFEST.json
├── tests/
│   └── test_stage1.py             # Stage 1 full verification suite (1,000 round-trips, KL, GRU, FP64)
├── data/
│   ├── eco/{a..e}.tsv             # Lichess ECO opening tables (3,865 positions)
│   ├── lichess_2026-11_pilot.meta.json
│   └── stage2/
│       ├── real_meta.json         # Exact 2026-10 provenance & skip counts
│       ├── real_stats.json        # Per-band termination, length, TC, resign-material stats
│       └── shards/*.done.json     # Verified shard summaries & SHA-256s (12/30 done)
├── results/
│   ├── stage0_summary.{md,json}   # Stage 0 pilot results
│   └── demo_v2_*.pgn              # Cross-OS verified sample encoded PGNs
├── MODELS_AND_DATA.md             # Exact weights links, commits, SHA-256s, setup commands
├── ROADMAP.md                     # Honest weak spots + detailed Stage 2/3/4 roadmap
└── requirements.txt
```

---

## Quick Try (After Setup in `MODELS_AND_DATA.md`)

```powershell
# Run Stage 1 verification suite
.\.venv\Scripts\python.exe -u tests\test_stage1.py

# Encode & decode a secret English message (2-sided Maia-3 FP64 + AC + Zala GRU)
.\.venv\Scripts\python.exe chess_babel.py encode --text "Meet me at the old bridge tomorrow at 9pm!" --gru --model maia3-5m --elo 1250 --codec ac --key "my-key" --out results\demo.pgn
.\.venv\Scripts\python.exe chess_babel.py decode --pgn results\demo.pgn --gru --model maia3-5m --elo 1250 --codec ac --key "my-key"

# 1-sided White-only mode (receiver skips Black's moves)
.\.venv\Scripts\python.exe chess_babel.py encode --text "meet at 9pm!" --gru --model maia3-5m --elo 1900 --side white --codec ac --key "my-key" --out results\demo_white.pgn
.\.venv\Scripts\python.exe chess_babel.py decode --pgn results\demo_white.pgn --gru --model maia3-5m --elo 1900 --side white --codec ac --key "my-key"
```

## Notes
- **100% offline research** on public Lichess archives — no live accounts/bots.
- **No model weights or raw PGN dumps are committed** — see [MODELS_AND_DATA.md](MODELS_AND_DATA.md).
- **ChessMimic (`1e4_ai`) is non-commercial** — download directly from upstream, do not redistribute weights.
