# Stage 0 Kill-Switch Pilot Results

- **Dataset:** `data\lichess_2026-11_pilot.jsonl` (20 games/band, pre-30s positions only)
- **Device:** `cpu`, PyTorch `2.16.0+cpu`

## Headline Metrics

| Model | Band | Games | Pre-30s Plies | H (b/ply) | CE (b/ply) | Gap CE−H | Top-1 | Mean Plies (pre-30s / full) | Total H bits/game (pre-30s / full proj.) | p < 2⁻¹⁶ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `maia3-5m` | `1200_1300` | 20 | 1,425 | 2.072 ± 0.025 | 2.060 ± 0.049 | -0.012 | 53.7% | 71.2 / 79.3 | 147.6 / 164.4 | 0 (0.00%) |
| `maia3-5m` | `1900_2000` | 20 | 1,236 | 1.915 ± 0.026 | 1.895 ± 0.052 | -0.020 | 57.0% | 61.8 / 76.5 | 118.4 / 146.4 | 0 (0.00%) |
| `chessmimic` | `1200_1300` | 20 | 1,425 | 2.089 ± 0.027 | 2.049 ± 0.049 | -0.039 | 53.4% | 71.2 / 79.3 | 148.8 / 165.7 | 0 (0.00%) |
| `chessmimic` | `1900_2000` | 20 | 1,236 | 1.980 ± 0.028 | 1.954 ± 0.053 | -0.026 | 55.7% | 61.8 / 76.5 | 122.4 / 151.4 | 0 (0.00%) |
| `chessmimic_book` | `1200_1300` | 20 | 1,425 | 2.059 ± 0.026 | 2.046 ± 0.049 | -0.013 | 53.0% | 71.2 / 79.3 | 146.7 / 163.4 | 0 (0.00%) |
| `chessmimic_book` | `1900_2000` | 20 | 1,236 | 1.941 ± 0.027 | 1.936 ± 0.054 | -0.006 | 55.6% | 61.8 / 76.5 | 120.0 / 148.4 | 0 (0.00%) |

> `chessmimic_book` blends ChessMimic's empirical `common_moves` table with the neural prior using weight `n / (n + 5)` so rare unseen human moves stay properly scored. Table coverage & raw unseen human-move rate:
> - `1200_1300`: covered 11.6% of pre-30s plies; raw table unseen human moves among covered plies: 1 (0.60%).
> - `1900_2000`: covered 17.7% of pre-30s plies; raw table unseen human moves among covered plies: 6 (2.74%).

## Kill-Switch Comparison (Low Elo − High Elo)

| Model | ΔH (b/ply) | ΔCE (b/ply) | Δ(pre-30s bits/game) | Δ(full proj. bits/game) | Δ(mean full plies) |
|---|---:|---:|---:|---:|---:|
| `maia3-5m` | +0.157 | +0.165 | +29.3 | +18.0 | +2.9 |
| `chessmimic` | +0.109 | +0.095 | +26.5 | +14.4 | +2.9 |
| `chessmimic_book` | +0.118 | +0.111 | +26.7 | +15.0 | +2.9 |

## Phase Breakdown

| Model | Band | Phase | Plies | H | CE | Gap | Top-1 | Table Cov. |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `maia3-5m` | `1200_1300` | opening | 240 | 2.264 | 2.381 | +0.118 | 51.2% | 0.0% |
| `maia3-5m` | `1200_1300` | middlegame | 667 | 2.143 | 2.053 | -0.090 | 53.5% | 0.0% |
| `maia3-5m` | `1200_1300` | endgame | 518 | 1.892 | 1.920 | +0.029 | 55.0% | 0.0% |
| `maia3-5m` | `1900_2000` | opening | 240 | 2.018 | 2.058 | +0.040 | 52.9% | 0.0% |
| `maia3-5m` | `1900_2000` | middlegame | 723 | 1.870 | 1.809 | -0.061 | 58.2% | 0.0% |
| `maia3-5m` | `1900_2000` | endgame | 273 | 1.945 | 1.978 | +0.033 | 57.5% | 0.0% |
| `chessmimic` | `1200_1300` | opening | 240 | 2.621 | 2.533 | -0.088 | 43.8% | 67.5% |
| `chessmimic` | `1200_1300` | middlegame | 667 | 2.086 | 2.016 | -0.070 | 55.2% | 0.6% |
| `chessmimic` | `1200_1300` | endgame | 518 | 1.846 | 1.868 | +0.023 | 55.6% | 0.0% |
| `chessmimic` | `1900_2000` | opening | 240 | 2.348 | 2.369 | +0.021 | 47.9% | 82.5% |
| `chessmimic` | `1900_2000` | middlegame | 723 | 1.870 | 1.795 | -0.075 | 58.8% | 2.9% |
| `chessmimic` | `1900_2000` | endgame | 273 | 1.948 | 2.013 | +0.065 | 54.6% | 0.0% |
| `chessmimic_book` | `1200_1300` | opening | 240 | 2.448 | 2.517 | +0.068 | 41.7% | 67.5% |
| `chessmimic_book` | `1200_1300` | middlegame | 667 | 2.085 | 2.016 | -0.070 | 55.0% | 0.6% |
| `chessmimic_book` | `1200_1300` | endgame | 518 | 1.846 | 1.868 | +0.023 | 55.6% | 0.0% |
| `chessmimic_book` | `1900_2000` | opening | 240 | 2.158 | 2.248 | +0.090 | 47.1% | 82.5% |
| `chessmimic_book` | `1900_2000` | middlegame | 723 | 1.867 | 1.803 | -0.064 | 58.8% | 2.9% |
| `chessmimic_book` | `1900_2000` | endgame | 273 | 1.948 | 2.013 | +0.065 | 54.6% | 0.0% |
