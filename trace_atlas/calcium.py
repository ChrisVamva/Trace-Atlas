"""Xenobot calcium traces -> per-cell band states (mode A pipeline).

Input traces are cells x frames matrices of per-cell z-scored calcium
signal (Varley et al. 2025 supplement; each row has mean 0, std 1).
Each cell's trace is discretised into three bands (low / mid / high)
by pooled-tertile thresholds, and transitions are pooled over cells
into a single 3x3 Markov kernel per recording.

This is the mode-A construction from RESEARCH.md section 3: simple and
robust on short recordings (a few hundred frames), at the cost of
discarding cross-cell synchrony (collective microstates are v2).
"""

from __future__ import annotations

import numpy as np


def tertile_thresholds(values: np.ndarray) -> tuple[float, float]:
    """First/second tertiles of the pooled values."""
    t1, t2 = np.quantile(np.asarray(values, dtype=float), [1 / 3, 2 / 3])
    return float(t1), float(t2)


def band_indices(
    traces: np.ndarray,
    thresholds: tuple[float, float] | None = None,
) -> np.ndarray:
    """Discretise cells x frames traces into bands 0 (low), 1, 2 (high).

    Thresholds default to the pooled tertiles of ``traces`` itself.
    """
    traces = np.asarray(traces, dtype=float)
    if traces.ndim != 2:
        raise ValueError("traces must be a 2D cells x frames matrix")
    if thresholds is None:
        thresholds = tertile_thresholds(traces)
    t1, t2 = thresholds
    return (traces >= t1).astype(int) + (traces >= t2).astype(int)


def transition_counts(
    bands: np.ndarray, n_bands: int = 3, lag: int = 1
) -> np.ndarray:
    """Lag-``lag`` transition counts pooled over all cells (rows).

    Pairs are ``bands[:, :-lag]`` -> ``bands[:, lag:]``; ``lag`` is
    guarded against ``shape[1]`` (frames), per the 2D bands matrix.
    """
    bands = np.asarray(bands)
    if bands.ndim != 2:
        raise ValueError("bands must be a 2D cells x frames matrix")
    if lag < 1:
        raise ValueError("lag must be >= 1")
    if lag >= bands.shape[1]:
        raise ValueError("lag must be < n_frames (bands.shape[1])")
    counts = np.zeros((n_bands, n_bands), dtype=int)
    src = bands[:, :-lag].ravel()
    dst = bands[:, lag:].ravel()
    np.add.at(counts, (src, dst), 1)
    return counts


def kernel_distance(a: np.ndarray, b: np.ndarray) -> float:
    """L1 distance between two kernels, summed over all entries."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("kernels must have the same shape")
    return float(np.abs(a - b).sum())


def kernel_from_counts(counts: np.ndarray) -> np.ndarray:
    """Row-normalise a counts matrix into a Markov kernel.

    Raises on an all-zero row: a band never left in the data has no
    estimable outgoing transitions, and silently inventing a row
    would hide exactly the finite-sample problem this tool exposes.
    """
    counts = np.asarray(counts, dtype=float)
    totals = counts.sum(axis=1, keepdims=True)
    if (totals == 0).any():
        raise ValueError("counts matrix has an all-zero row")
    return counts / totals


def pooled_sampled_counts(
    bands: np.ndarray, visible: list[int], n_bands: int = 3
) -> np.ndarray:
    """Pooled sampled-trace counts for one observer window.

    Per cell: delete hidden-band frames, then count consecutive
    transitions among the visible bands (excursions through hidden
    frames become direct visible transitions). Summed over cells.
    This is NOT the visible submatrix of the lag-1 counts.
    """
    bands = np.asarray(bands)
    index = {state: i for i, state in enumerate(visible)}
    counts = np.zeros((len(visible), len(visible)), dtype=int)
    for row in bands:
        sub = [index[s] for s in row if s in index]
        for src, dst in zip(sub, sub[1:]):
            counts[src, dst] += 1
    return counts


def exemplar_cell(bands: np.ndarray) -> int:
    """Index of the cell with the most band changes (ties: lowest)."""
    bands = np.asarray(bands)
    changes = (bands[:, 1:] != bands[:, :-1]).sum(axis=1)
    return int(np.argmax(changes))


def occupancy(bands: np.ndarray, n_bands: int = 3) -> np.ndarray:
    """Fraction of all cell-frames in each band."""
    bands = np.asarray(bands)
    counts = np.bincount(bands.ravel(), minlength=n_bands)
    return counts / counts.sum()
