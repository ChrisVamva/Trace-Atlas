"""Collective per-frame features of a multi-cell trace.

``frame_features`` reduces a cells x frames matrix of per-cell z-scored
traces to one value per frame for each of five bot-invariant features:

- ``mean_signal``: mean over cells.
- ``active_fraction``: fraction of cells with z > 1.
- ``rss``: root-sum-square over cells, ``sqrt(sum(z^2))`` — the
  co-fluctuation measure used by Varley et al. (2025).
- ``participation_ratio``: ``(sum z^2)^2 / (n_cells * sum z^4)``, the
  effective fraction of cells participating in a frame; defined as 0.0
  for an all-zero frame.
- ``std_signal``: population std over cells.

All five are computable regardless of which/how many cells a bot has,
which is what makes cross-bot comparison meaningful.
"""

from __future__ import annotations

import numpy as np


def frame_features(traces: np.ndarray) -> dict[str, np.ndarray]:
    """Per-frame collective features of a cells x frames z-scored trace.

    Returns a dict with keys in definition order — ``mean_signal``,
    ``active_fraction``, ``rss``, ``participation_ratio``, ``std_signal``
    — each a 1D array with one entry per frame.
    """
    traces = np.asarray(traces, dtype=float)
    if traces.ndim != 2 or traces.shape[0] == 0:
        raise ValueError("traces must be a non-empty 2D cells x frames array")

    n_cells = traces.shape[0]
    z2 = traces**2
    sum_z2 = z2.sum(axis=0)

    # Zero frame -> sum_z4 == 0 too; guard the ratio instead of dividing by 0.
    participation_ratio = np.zeros_like(sum_z2)
    np.divide(
        sum_z2**2,
        n_cells * (z2**2).sum(axis=0),
        out=participation_ratio,
        where=sum_z2 > 0,
    )

    return {
        "mean_signal": traces.mean(axis=0),
        "active_fraction": (traces > 1).mean(axis=0),
        "rss": np.sqrt(sum_z2),
        "participation_ratio": participation_ratio,
        "std_signal": traces.std(axis=0),
    }


def smoothed_features(
    traces: np.ndarray, window: int = 5
) -> dict[str, np.ndarray]:
    """Centred rolling mean of ``frame_features`` per feature.

    ``window`` must be a positive odd int; the centred window is
    clipped at the edges (edge-shrunk), so each output averages the
    frames that fall inside the recording. Keys and their order match
    ``frame_features``.
    """
    if (
        isinstance(window, bool)
        or not isinstance(window, (int, np.integer))
        or window < 1
        or window % 2 == 0
    ):
        raise ValueError(f"window={window!r} must be a positive odd int")
    feats = frame_features(traces)
    if window == 1:
        return feats
    half = window // 2
    out: dict[str, np.ndarray] = {}
    for name, values in feats.items():
        cumsum = np.concatenate([[0.0], np.cumsum(values)])
        idx = np.arange(values.shape[0])
        lo = np.maximum(idx - half, 0)
        hi = np.minimum(idx + half + 1, values.shape[0])
        out[name] = (cumsum[hi] - cumsum[lo]) / (hi - lo)
    return out
