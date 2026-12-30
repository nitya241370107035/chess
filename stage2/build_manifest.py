"""Merge Stage 2 real + stego shards into dataset.jsonl and write MANIFEST.json."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "stage2"
SHARDS = DATA_DIR / "shards"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    out_path = DATA_DIR / "dataset.jsonl"
    real_path = DATA_DIR / "real_human.jsonl"
    inputs = [real_path] + sorted(SHARDS.glob("*.jsonl"))
    total = 0
    verified = 0
    by_src: Counter[tuple[str, str]] = Counter()
    term_by_src: dict[str, Counter[str]] = {}
    bits_by_src: dict[str, list[float]] = {}
    plies_by_src: dict[str, list[int]] = {}
    file_hashes = {}

    with open(out_path, "w", encoding="utf-8") as fout:
        for p in inputs:
            if not p.exists():
                continue
            file_hashes[str(p.relative_to(ROOT))] = sha256_file(p)
            with open(p, "r", encoding="utf-8") as fin:
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    fout.write(line + "\n")
                    total += 1
                    if r.get("decode_verified") is True:
                        verified += 1
                    src = r["source"]
                    by_src[(src, r["elo_band"])] += 1
                    term_by_src.setdefault(src, Counter())[r["termination_type"]] += 1
                    plies_by_src.setdefault(src, []).append(r["total_plies"])
                    if src != "real_human" and r.get("raw_bits_embedded", 0) > 0:
                        bits_by_src.setdefault(src, []).append(r["bits_per_ply"])

    summary_rows = []
    for src in sorted(term_by_src.keys()):
        n = sum(term_by_src[src].values())
        avg_pl = sum(plies_by_src[src]) / n
        avg_bpp = sum(bits_by_src[src]) / len(bits_by_src[src]) if src in bits_by_src else 0.0
        terms = {k: round(v / n, 3) for k, v in term_by_src[src].items()}
        summary_rows.append({
            "source": src,
            "games": n,
            "mean_plies": round(avg_pl, 2),
            "mean_bits_per_ply": round(avg_bpp, 4),
            "termination_frac": terms,
        })

    manifest = {
        "total_games": total,
        "decode_verified_count": verified,
        "decode_verified_pct": round(100.0 * verified / total, 4) if total else 0.0,
        "dataset_sha256": sha256_file(out_path),
        "input_hashes": file_hashes,
        "summary_by_source": summary_rows,
        "counts_by_source_band": {f"{s}__{b}": c for (s, b), c in sorted(by_src.items())},
    }
    (DATA_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Merged {total:,} games -> {out_path} (decode_verified={verified:,}/{total:,} = {manifest['decode_verified_pct']}%)")
    for row in summary_rows:
        print(f"  {row['source']:22s} | n={row['games']:5d} | plies={row['mean_plies']:5.1f} | b/ply={row['mean_bits_per_ply']:.3f} | terms={row['termination_frac']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
