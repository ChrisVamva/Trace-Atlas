"""Lag sweep diagnostic (v2 Task 1, Gate G1).

For each tau in {1, 2, 5, 10, 20, 40} and each of the 28 raw xenobot
recordings in data/raw/calcium_data/ (Varley et al. 2025, CC BY-NC):
  - discretise into Low/Mid/High bands by pooled tertiles (once, over
    the full recording, so half-kernels share one band definition)
  - pooled lag-tau kernel via transition_counts(bands, lag=tau)
  - mean diagonal of that kernel
  - within-bot split-half distance: kernel_distance between the
    first-half-frames kernel and the second-half-frames kernel
Cross-bot distances are all pairwise kernel_distance values between
bots at the same tau. Gate G1: a tau window is a candidate when
median cross-bot distance >= 2x median split-half distance.

Raw .npz files stay in data/raw/ (gitignored); regenerate with
scripts/fetch_calcium.py first. Run: python scripts/lag_sweep.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trace_atlas.calcium import (  # noqa: E402
    band_indices,
    kernel_distance,
    kernel_from_counts,
    transition_counts,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "calcium_data"
OUT = ROOT / "docs" / "analysis-lag-sweep.md"

CITATION = (
    "Varley, Pai, Grasso, Lunshof, Levin & Bongard (2025), "
    "Identification of brain-like complex information architectures in "
    "embryonic tissue of Xenopus laevis organoids, Communicative & "
    "Integrative Biology. DOI 10.1080/19420889.2025.2568307 (PMC12520083)."
)
TAUS = [1, 2, 5, 10, 20, 40]


def kernel_at(bands: np.ndarray, tau: int) -> np.ndarray:
    return kernel_from_counts(transition_counts(bands, lag=tau))


def dist_stats(values: np.ndarray) -> dict[str, float]:
    return {
        "n": len(values),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "min": float(np.min(values)),
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
        "max": float(np.max(values)),
    }


def fmt_stats(label: str, s: dict[str, float]) -> str:
    return (
        f"| {label} | {int(s['n'])} | {s['median']:.4f} | {s['mean']:.4f} "
        f"| {s['min']:.4f} | {s['q25']:.4f} | {s['q75']:.4f} "
        f"| {s['max']:.4f} |"
    )


def main() -> None:
    files = sorted(RAW_DIR.glob("xenobot_series_*.npz"))
    if not files:
        raise SystemExit(f"no raw series under {RAW_DIR}; run fetch_calcium.py")

    bots: list[tuple[str, np.ndarray]] = []  # (series label, bands)
    for path in files:
        with np.load(path) as z:
            traces = z[z.files[0]]
        if traces.ndim != 2:
            raise ValueError(f"{path.name}: expected 2D, got {traces.shape}")
        label = path.stem.replace("xenobot_series_", "")
        bots.append((label, band_indices(traces)))

    rows: list[dict] = []
    for tau in TAUS:
        kernels, diagonals, split_half = [], [], []
        for _label, bands in bots:
            kernels.append(kernel_at(bands, tau))
            diagonals.append(float(np.mean(np.diag(kernels[-1]))))
            half = bands.shape[1] // 2
            split_half.append(
                kernel_distance(
                    kernel_at(bands[:, :half], tau),
                    kernel_at(bands[:, half:], tau),
                )
            )
        cross = np.array(
            [kernel_distance(a, b) for a, b in itertools.combinations(kernels, 2)]
        )
        cstats, sstats = dist_stats(cross), dist_stats(np.array(split_half))
        rows.append(
            {
                "tau": tau,
                "mean_diagonal": float(np.mean(diagonals)),
                "cross": cstats,
                "split": sstats,
                "split_values": split_half,
                "gate": cstats["median"] >= 2 * sstats["median"],
            }
        )

    gate_rows = [r for r in rows if r["gate"]]
    if gate_rows:
        taus_str = ", ".join(f"τ={r['tau']}" for r in gate_rows)
        gate_text = (
            f"**Gate G1 passes at {taus_str}**: median cross-bot distance "
            f"is >= 2x the median split-half distance there. Those tau "
            f"count as the candidate window for mode-A fingerprints."
        )
    else:
        gate_text = (
            "**Gate G1 fails at every tau**: no tau satisfies median "
            "cross-bot distance >= 2x median split-half distance, so "
            "mode-A fingerprints at these lags are indistinguishable "
            "from within-bot noise. Per the plan, skip to Task 2 with "
            "collective mode as primary (not optional), and record "
            "that change here."
        )

    lines = [
        "# Lag sweep diagnostic (v2 Task 1)",
        "",
        f"Source: {CITATION} Raw series in gitignored `data/raw/`; "
        "this doc holds only derived aggregates. CC BY-NC.",
        "",
        "Method: per recording, bands from pooled tertiles of the full "
        "trace; lag-τ kernel = row-normalised pooled "
        "`transition_counts(bands, lag=τ)`. Split-half = same bot, "
        "first vs second half of frames (bands cut in half, shared "
        "thresholds), L1 `kernel_distance` between the two half-kernels. "
        "Cross-bot = all pairwise L1 distances between bots at that τ. "
        "Mean diagonal = mean over bots of the mean of the 3 kernel "
        "diagonal entries (persistence).",
        "",
        f"Bots: {len(bots)} recordings "
        f"({bots[0][0]}..{bots[-1][0]}, gaps are missing series numbers).",
        "",
        "## Per-τ summary",
        "",
        "| τ | mean diagonal | cross-bot median | split-half median "
        "| ratio (cross/split) | G1 (≥2×) |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        ratio = r["cross"]["median"] / r["split"]["median"]
        lines.append(
            f"| {r['tau']} | {r['mean_diagonal']:.4f} "
            f"| {r['cross']['median']:.4f} | {r['split']['median']:.4f} "
            f"| {ratio:.2f} | {'yes' if r['gate'] else 'no'} |"
        )
    lines += ["", gate_text, ""]
    for r in rows:
        lines += [
            f"## τ = {r['tau']}",
            "",
            "| distribution | n | median | mean | min | q25 | q75 | max |",
            "|---|---|---|---|---|---|---|---|",
            fmt_stats("cross-bot", r["cross"]),
            fmt_stats("split-half (within-bot)", r["split"]),
            "",
        ]
    lines += [
        "## Per-bot split-half distances",
        "",
        "| series | " + " | ".join(f"τ={t}" for t in TAUS) + " |",
        "|---|" + "---|" * len(TAUS),
    ]
    for i, (label, _bands) in enumerate(bots):
        vals = " | ".join(f"{r['split_values'][i]:.4f}" for r in rows)
        lines.append(f"| {label} | {vals} |")
    lines.append("")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    for r in rows:
        ratio = r["cross"]["median"] / r["split"]["median"]
        print(
            f"tau={r['tau']:>2} diag={r['mean_diagonal']:.4f} "
            f"cross_med={r['cross']['median']:.4f} "
            f"split_med={r['split']['median']:.4f} ratio={ratio:.2f} "
            f"gate={'yes' if r['gate'] else 'no'}"
        )
    print(f"{len(bots)} bots -> {OUT}")


if __name__ == "__main__":
    main()
