# Stage 0 Kill-Switch Pilot Results

- **Dataset:** `data\lichess_2026-11_pilot.jsonl` (all games/band, pre-30s positions only)
- **Device:** `cpu`, PyTorch `2.16.0+cpu`

## Headline Metrics

| Model | Band | Games | Pre-30s Plies | H (b/ply) | CE (b/ply) | Gap CE−H | Top-1 | Mean Plies (pre-30s / full) | Total H bits/game (pre-30s / full proj.) | p < 2⁻¹⁶ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `maia3-5m` | `1200_1300` | 500 | 30,328 | 2.107 ± 0.005 | 2.091 ± 0.011 | -0.015 | 52.8% | 60.7 / 68.9 | 127.8 / 145.1 | 0 (0.00%) |
| `maia3-5m` | `1900_2000` | 500 | 31,421 | 1.888 ± 0.005 | 1.877 ± 0.010 | -0.011 | 56.6% | 62.8 / 74.9 | 118.6 / 141.4 | 3 (0.01%) |
| `chessmimic` | `1200_1300` | 500 | 30,328 | 2.138 ± 0.006 | 2.113 ± 0.011 | -0.025 | 52.5% | 60.7 / 68.9 | 129.7 / 147.3 | 0 (0.00%) |
| `chessmimic` | `1900_2000` | 500 | 31,421 | 1.937 ± 0.005 | 1.906 ± 0.010 | -0.031 | 56.3% | 62.8 / 74.9 | 121.7 / 145.1 | 1 (0.00%) |
| `chessmimic_book` | `1200_1300` | 500 | 30,328 | 2.097 ± 0.006 | 2.107 ± 0.011 | +0.010 | 52.5% | 60.7 / 68.9 | 127.2 / 144.5 | 3 (0.01%) |
| `chessmimic_book` | `1900_2000` | 500 | 31,421 | 1.901 ± 0.005 | 1.886 ± 0.010 | -0.014 | 56.7% | 62.8 / 74.9 | 119.4 / 142.4 | 5 (0.02%) |

> `chessmimic_book` blends ChessMimic's empirical `common_moves` table with the neural prior using weight `n / (n + 5)` so rare unseen human moves stay properly scored. Table coverage & raw unseen human-move rate:
> - `1200_1300`: covered 14.6% of pre-30s plies; raw table unseen human moves among covered plies: 87 (1.96%).
> - `1900_2000`: covered 17.1% of pre-30s plies; raw table unseen human moves among covered plies: 91 (1.69%).

## Kill-Switch Comparison (Low Elo − High Elo)

| Model | ΔH (b/ply) | ΔCE (b/ply) | Δ(pre-30s bits/game) | Δ(full proj. bits/game) | Δ(mean full plies) |
|---|---:|---:|---:|---:|---:|
| `maia3-5m` | +0.219 | +0.214 | +9.2 | +3.7 | -6.0 |
| `chessmimic` | +0.201 | +0.207 | +7.9 | +2.1 | -6.0 |
| `chessmimic_book` | +0.196 | +0.221 | +7.8 | +2.1 | -6.0 |

## Phase Breakdown

| Model | Band | Phase | Plies | H | CE | Gap | Top-1 | Table Cov. |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `maia3-5m` | `1200_1300` | opening | 6,000 | 2.241 | 2.296 | +0.056 | 48.4% | 0.0% |
| `maia3-5m` | `1200_1300` | middlegame | 16,725 | 2.165 | 2.129 | -0.035 | 52.1% | 0.0% |
| `maia3-5m` | `1200_1300` | endgame | 7,603 | 1.874 | 1.846 | -0.028 | 57.9% | 0.0% |
| `maia3-5m` | `1900_2000` | opening | 6,000 | 1.994 | 1.985 | -0.008 | 53.8% | 0.0% |
| `maia3-5m` | `1900_2000` | middlegame | 17,491 | 1.924 | 1.926 | +0.002 | 55.7% | 0.0% |
| `maia3-5m` | `1900_2000` | endgame | 7,930 | 1.727 | 1.686 | -0.040 | 60.8% | 0.0% |
| `chessmimic` | `1200_1300` | opening | 6,000 | 2.579 | 2.503 | -0.077 | 43.5% | 70.9% |
| `chessmimic` | `1200_1300` | middlegame | 16,725 | 2.120 | 2.109 | -0.011 | 52.9% | 1.1% |
| `chessmimic` | `1200_1300` | endgame | 7,603 | 1.828 | 1.815 | -0.013 | 58.5% | 0.0% |
| `chessmimic` | `1900_2000` | opening | 6,000 | 2.308 | 2.255 | -0.053 | 48.2% | 80.1% |
| `chessmimic` | `1900_2000` | middlegame | 17,491 | 1.907 | 1.904 | -0.004 | 56.6% | 3.3% |
| `chessmimic` | `1900_2000` | endgame | 7,930 | 1.722 | 1.646 | -0.076 | 61.7% | 0.0% |
| `chessmimic_book` | `1200_1300` | opening | 6,000 | 2.379 | 2.468 | +0.089 | 43.9% | 70.9% |
| `chessmimic_book` | `1200_1300` | middlegame | 16,725 | 2.118 | 2.110 | -0.008 | 52.8% | 1.1% |
| `chessmimic_book` | `1200_1300` | endgame | 7,603 | 1.828 | 1.815 | -0.013 | 58.5% | 0.0% |
| `chessmimic_book` | `1900_2000` | opening | 6,000 | 2.133 | 2.149 | +0.016 | 50.3% | 80.1% |
| `chessmimic_book` | `1900_2000` | middlegame | 17,491 | 1.902 | 1.905 | +0.003 | 56.6% | 3.3% |
| `chessmimic_book` | `1900_2000` | endgame | 7,930 | 1.722 | 1.646 | -0.076 | 61.7% | 0.0% |
