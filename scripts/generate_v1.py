"""Build data/v1.json: per-bot pooled band kernels from the real
xenobot calcium supplement (Varley et al. 2025, CC BY-NC).

For each of the 28 recordings (cells x frames, per-cell z-scored):
  - discretise into Low/Mid/High bands by pooled tertiles
  - pool lag-1 transitions over all cells -> 3x3 kernel + counts
  - playback run = band sequence of the most transition-rich cell

The committed JSON holds only these derived aggregates (kernel,
counts, one cell's band sequence as small integers, summary stats)
plus full source attribution. Raw .npz files stay in data/raw/
(gitignored); regenerate with scripts/fetch_calcium.py first.

Run:  python scripts/fetch_calcium.py && python scripts/generate_v1.py
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trace_atlas.calcium import (  # noqa: E402
    band_indices,
    exemplar_cell,
    kernel_from_counts,
    occupancy,
    pooled_sampled_counts,
    tertile_thresholds,
    transition_counts,
)
from trace_atlas.kernel import stationary_distribution, validate_kernel  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "calcium_data"
OUT = ROOT / "data" / "v1.json"

CITATION = (
    "Varley, Pai, Grasso, Lunshof, Levin & Bongard (2025), "
    "Identification of brain-like complex information architectures in "
    "embryonic tissue of Xenopus laevis organoids, Communicative & "
    "Integrative Biology. DOI 10.1080/19420889.2025.2568307 (PMC12520083)."
)
SOURCE_URL = (
    "https://www.ebi.ac.uk/europepmc/webservices/rest/"
    "PMC12520083/supplementaryFiles"
)
POSITIONS = [(0.30, 0.28), (0.70, 0.28), (0.50, 0.72)]
BAND_LABELS = ["Low", "Mid", "High"]


def bot_dataset(path: Path) -> dict:
    with np.load(path) as z:
        traces = z[z.files[0]]
    if traces.ndim != 2:
        raise ValueError(
            f"{path.name}: expected 2D cells x frames, "
            f"got {traces.shape}")
    n_cells, n_frames = traces.shape

    thresholds = tertile_thresholds(traces.ravel())
    bands = band_indices(traces, thresholds)
    counts = transition_counts(bands)
    kernel = validate_kernel(kernel_from_counts(counts))
    exemplar = exemplar_cell(bands)
    occ = occupancy(bands)

    series_no = path.stem.replace("xenobot_series_", "")
    return {
        "id": f"xenobot-{series_no}",
        "label": f"Xenobot Ca²⁺ series {series_no} (real data)",
        "description": (
            f"Real basal-xenobot calcium recording: {n_cells} cells × "
            f"{n_frames} frames. Bands are pooled tertiles of the "
            f"z-scored signal (cuts at {thresholds[0]:.2f} and "
            f"{thresholds[1]:.2f}); band occupancy "
            f"{occ[0]:.0%}/{occ[1]:.0%}/{occ[2]:.0%}. Kernel and sampled "
            f"trace pool transitions over all cells; playback shows cell "
            f"#{exemplar + 1}, the most transition-rich cell. "
            f"Source: {CITATION} Licence CC BY-NC — derived aggregates "
            f"only; raw data via the fetch script, not vendored."
        ),
        "states": [
            {"id": i, "label": BAND_LABELS[i], "community": 0,
             "x": POSITIONS[i][0], "y": POSITIONS[i][1]}
            for i in range(3)
        ],
        "kernel": kernel.tolist(),
        "stationary": stationary_distribution(kernel).tolist(),
        "run": bands[exemplar].astype(int).tolist(),
        "sampledCounts": counts.astype(int).tolist(),
        "sampledWindows": {
            ",".join(str(s) for s in subset): pooled_sampled_counts(
                bands, list(subset)).astype(int).tolist()
            for r in (1, 2, 3)
            for subset in itertools.combinations([0, 1, 2], r)
        },
        "source": {
            "citation": CITATION,
            "doi": "10.1080/19420889.2025.2568307",
            "pmcid": "PMC12520083",
            "licence": "CC BY-NC 4.0 (source paper)",
            "fetchedFrom": SOURCE_URL,
            "seriesFile": path.name,
            "nCells": int(n_cells),
            "nFrames": int(n_frames),
            "bandThresholds": [float(thresholds[0]), float(thresholds[1])],
            "exemplarCell": int(exemplar),
        },
    }


def main() -> None:
    files = sorted(RAW_DIR.glob("xenobot_series_*.npz"))
    if not files:
        raise SystemExit(
            f"no series files in {RAW_DIR} — "
            "run scripts/fetch_calcium.py first")
    datasets = [bot_dataset(p) for p in files]
    payload = {
        "meta": {
            "generatedBy": "scripts/generate_v1.py",
            "note": (
                "Derived aggregates from Varley et al. (2025) CC BY-NC "
                "supplement. Raw recordings are fetched by "
                "scripts/fetch_calcium.py into data/raw/ (gitignored) "
                "and are not committed."
            ),
            "source": {
                "citation": CITATION,
                "licence": "CC BY-NC 4.0",
                "fetchedFrom": SOURCE_URL,
            },
        },
        "datasets": datasets,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    for ds in datasets:
        k = np.array(ds["kernel"])
        src = ds["source"]
        print(f"{ds['id']}: {src['nCells']} cells x {src['nFrames']} frames, "
              f"diag={np.diag(k).round(2)}")
    size_kb = OUT.stat().st_size / 1024
    print(f"{len(datasets)} datasets -> {OUT} ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
