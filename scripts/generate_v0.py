"""Generate the v0 spike datasets (``data/v0.json``).

Two synthetic kernels, both fully deterministic:

1. ``paper-rgb`` — the Q_rgb matrix from Hoffman et al. (2025) eq. (8),
   with a seeded simulated run. Used for maths verification in the UI.
2. ``synthetic-12`` — a 12-state kernel with 3 communities of 4 states
   (within-community probability ≈ 0.82), jittered with a fixed seed,
   plus a seeded 6000-step simulated run. Used to exercise the atlas
   map, communities and walk playback. NOT biological data.

Run:  python scripts/generate_v0.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trace_atlas.kernel import stationary_distribution, validate_kernel  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "v0.json"


def simulate(
    kernel: np.ndarray, start: int, steps: int, seed: int
) -> list[int]:
    rng = np.random.default_rng(seed)
    cumulative = np.cumsum(kernel, axis=1)
    run = [start]
    current = start
    for _ in range(steps - 1):
        current = int(np.searchsorted(cumulative[current], rng.random()))
        current = min(current, kernel.shape[1] - 1)
        run.append(current)
    return run


def circle_positions(
    communities: list[int], per_community: int = 4
) -> list[tuple[float, float]]:
    """Stable precomputed layout: community centres on a triangle,
    states on a small circle around their centre."""
    centres = [(0.22, 0.68), (0.78, 0.68), (0.50, 0.20)]
    positions: list[tuple[float, float]] = []
    counters: dict[int, int] = {}
    for comm in communities:
        idx = counters.get(comm, 0)
        counters[comm] = idx + 1
        cx, cy = centres[comm % len(centres)]
        angle = 2 * math.pi * idx / per_community - math.pi / 2
        positions.append((cx + 0.13 * math.cos(angle),
                          cy + 0.13 * math.sin(angle)))
    return positions


def paper_rgb() -> dict:
    kernel = validate_kernel(np.array([
        [0.2, 0.3, 0.5],
        [0.5, 0.1, 0.4],
        [0.4, 0.5, 0.1],
    ]))
    labels = ["Red", "Green", "Blue"]
    positions = [(0.28, 0.30), (0.72, 0.30), (0.50, 0.72)]
    return {
        "id": "paper-rgb",
        "label": "Paper example — Q_rgb (Hoffman et al. 2025, eq. 8)",
        "description": (
            "The 3-state kernel printed in Traces of Consciousness. "
            "Trace on {Red, Green}: paper eq. 9 row 1 (.4222/.5778) "
            "matches the Schur formula; row 2 as printed (.7071/.2929) "
            "does not — the verified value is .6778/.3222 (see RESEARCH.md)."
        ),
        "states": [
            {"id": i, "label": labels[i], "community": 0,
             "x": positions[i][0], "y": positions[i][1]}
            for i in range(3)
        ],
        "kernel": kernel.tolist(),
        "stationary": stationary_distribution(kernel).tolist(),
        "run": simulate(kernel, start=0, steps=1200, seed=7),
    }


def synthetic_12() -> dict:
    rng = np.random.default_rng(42)
    n, per = 12, 4
    kernel = np.full((n, n), 0.18 / (n - per))  # cross-community mass
    for i in range(n):
        comm = i // per
        for j in range(n):
            if j // per == comm:
                kernel[i, j] = 0.28 if j == i else 0.18
    kernel *= rng.uniform(0.85, 1.15, size=(n, n))  # deterministic jitter
    kernel /= kernel.sum(axis=1, keepdims=True)
    kernel = validate_kernel(kernel)
    communities = [i // per for i in range(n)]
    positions = circle_positions(communities, per)
    return {
        "id": "synthetic-12",
        "label": "Synthetic 12-state kernel (3 communities × 4 states)",
        "description": (
            "Seeded synthetic kernel built for the v0 spike: ~82% of each "
            "row's mass stays inside its community. The run is simulated "
            "from the kernel (6000 steps). This is NOT biological data."
        ),
        "states": [
            {"id": i, "label": f"S{i + 1}", "community": communities[i],
             "x": positions[i][0], "y": positions[i][1]}
            for i in range(n)
        ],
        "kernel": kernel.tolist(),
        "stationary": stationary_distribution(kernel).tolist(),
        "run": simulate(kernel, start=0, steps=6000, seed=123),
    }


def main() -> None:
    payload = {
        "meta": {
            "generatedBy": "scripts/generate_v0.py",
            "note": (
                "v0 spike: synthetic kernels + simulated runs only. "
                "No Levin-lab data in this file."
            ),
        },
        "datasets": [paper_rgb(), synthetic_12()],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    for ds in payload["datasets"]:
        k = np.array(ds["kernel"])
        print(f"{ds['id']}: {k.shape[0]} states, run={len(ds['run'])} steps, "
              f"row sums ok={np.allclose(k.sum(axis=1), 1.0)}")
    print(f"wrote {OUT} ({OUT.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
