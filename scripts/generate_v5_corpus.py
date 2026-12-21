"""Generate the v5 Arm S corpus (toy FHN fallback) into data/raw/synthetic/.

Reproducible from the frozen seeds in trace_atlas/synthetic.py. Bulk arrays
are gitignored (data/raw/); the manifest JSON is the committed record.
Run from the repo root:  python scripts/generate_v5_corpus.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trace_atlas.synthetic import (  # noqa: E402
    BLOCKED_D,
    BLOCKED_SEEDS,
    CONTROL_D,
    CONTROL_SEEDS,
    condition_contrast,
    generate_toy_corpus,
    mean_pairwise_corr,
)

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "synthetic"

BETSE_SMOKE = {
    "pinned_commit": "97b2b070e9b4ff8a6b4eecd484c81d3e80c369f7",
    "pinned_commit_retrieval": "FAILED: git fetch -> 'not our ref 97b2b07...'; "
    "GitHub API GET /repos/betsee/betse/commits/97b2b07... -> 422 "
    "'No commit found for SHA' (commit absent from upstream betsee/betse)",
    "head_smoke": "BETSE 1.5.1 (HEAD 4bba0624) installed in a Python 3.11 venv; "
    "bundled circle config (betse_test/_data/v0.5.0/yaml) ran headless in "
    "41.74 s for a 1.0 s sim (10 sampled frames), sim file 300,817,739 raw bytes",
    "production_estimate": "1000 frames/recording = 100x the smoke steps -> "
    "~70 min/recording x 40 recordings ~= 46 h: infeasible",
    "trigger": "fallback fired automatically per frozen rule: pinned-commit "
    "smoke unavailable + production-scale BETSE run infeasible",
}


def main() -> None:
    corpus = generate_toy_corpus()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = []
    for record in corpus:
        name = f"{record.condition}_{record.seed}.npz"
        path = OUT_DIR / name
        np.savez_compressed(
            path,
            traces=record.traces,
            condition=record.condition,
            seed=record.seed,
        )
        files.append(
            {
                "file": name,
                "condition": record.condition,
                "seed": record.seed,
                "shape": list(record.traces.shape),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    per_condition = {
        cond: float(
            np.mean(
                [mean_pairwise_corr(r) for r in corpus if r.condition == cond]
            )
        )
        for cond in ("control", "blocked")
    }
    contrast = condition_contrast(corpus)
    manifest = {
        "generator": "toy-fhn-fallback",
        "scope_label": "toy generator, not BETSE/biology; synthetic benchmark "
        "of construction recovery under known ground truth only",
        "betse_smoke": BETSE_SMOKE,
        "equations": {
            "grid": 12,
            "steps": 4000,
            "dt": 0.1,
            "record_every": 4,
            "Icell": "N(0.5, 0.35) per cell, seeded per recording",
            "acell": "N(0.7, 0.15) per cell, seeded per recording",
            "noise": "N(0, 0.05*sqrt(dt)) per cell-step, added in dV",
            "coupling_D": {"control": CONTROL_D, "blocked": BLOCKED_D},
            "seeds": {
                "control": list(CONTROL_SEEDS),
                "blocked": list(BLOCKED_SEEDS),
            },
        },
        "n_recordings": len(corpus),
        "frames_per_recording": int(corpus[0].traces.shape[1]),
        "cells_per_recording": int(corpus[0].traces.shape[0]),
        "g0": {
            "definition": "mean over recordings of per-recording mean pairwise "
            "correlation of per-cell z-scored traces, per condition; "
            "contrast = |control - blocked|",
            "per_condition_mean_pairwise_corr": per_condition,
            "contrast": contrast,
            "threshold": 0.20,
            "pass": bool(contrast >= 0.20),
        },
        "files": files,
        "regenerate": "python scripts/generate_v5_corpus.py",
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(files)} recordings to {OUT_DIR}")
    print(f"G0 contrast={contrast:.4f} (>=0.20: {contrast >= 0.20})")


if __name__ == "__main__":
    main()
