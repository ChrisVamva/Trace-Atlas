"""v5 analysis: corpus loading + Gate G0 (Task 2). Tasks 3-4 extend this.

Run from the repo root:  python scripts/v5_analysis.py
Loads data/raw/synthetic/*.npz produced by scripts/generate_v5_corpus.py
and prints the G0 synchrony-contrast verdict recorded in docs/analysis-v5.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trace_atlas.synthetic import Recording, condition_contrast, mean_pairwise_corr  # noqa: E402

CORPUS_DIR = (
    Path(__file__).resolve().parent.parent / "data" / "raw" / "synthetic"
)
G0_THRESHOLD = 0.20


def load_corpus(corpus_dir: Path = CORPUS_DIR) -> list[Recording]:
    """Load every *.npz recording (control first, then blocked, by seed)."""
    records: list[Recording] = []
    for path in sorted(corpus_dir.glob("*.npz")):
        with np.load(path) as data:
            records.append(
                Recording(
                    traces=data["traces"],
                    condition=str(data["condition"]),
                    seed=int(data["seed"]),
                )
            )
    records.sort(key=lambda r: (r.condition != "control", r.seed))
    return records


def g0_result(records: list[Recording]) -> dict:
    """Gate G0: |mean pairwise corr difference between conditions| >= 0.20."""
    per_condition = {
        cond: float(
            np.mean([mean_pairwise_corr(r) for r in records if r.condition == cond])
        )
        for cond in ("control", "blocked")
    }
    contrast = condition_contrast(records)
    return {
        "per_condition_mean_pairwise_corr": per_condition,
        "contrast": contrast,
        "threshold": G0_THRESHOLD,
        "pass": bool(contrast >= G0_THRESHOLD),
    }


def main() -> None:
    records = load_corpus()
    result = g0_result(records)
    print(f"recordings: {len(records)}")
    for cond, mean_corr in result["per_condition_mean_pairwise_corr"].items():
        print(f"  {cond}: mean pairwise corr = {mean_corr:.4f}")
    print(f"G0 contrast = {result['contrast']:.4f} (threshold {G0_THRESHOLD})")
    print("G0 verdict:", "PASS" if result["pass"] else "FAIL")


if __name__ == "__main__":
    main()
