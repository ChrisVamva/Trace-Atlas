"""Tests for scripts/v3_analysis.py importable helpers (Task 2)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "v3_analysis", ROOT / "scripts" / "v3_analysis.py"
)
v3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v3)


def test_pooled_counts_never_cross_bot_boundary():
    # Concatenating would add a spurious 1 -> 1 pair between the bots.
    counts = v3.pooled_counts([np.array([0, 1]), np.array([1, 0])], k=2, lag=1)
    assert counts.tolist() == [[0, 1], [1, 0]]


def test_pooled_kernel_rows_sum_to_one():
    kernel, counts = v3.pooled_kernel(
        [np.array([0, 1, 0, 1]), np.array([1, 1, 0])], k=2, lag=1
    )
    assert kernel.tolist() == [[0.0, 1.0], [2 / 3, 1 / 3]]
    assert counts.tolist() == [[0, 2], [2, 1]]


def test_pooled_kernel_zero_row_raises():
    with pytest.raises(ValueError, match="no outgoing"):
        v3.pooled_kernel([np.array([0, 0, 0])], k=2, lag=1)


def test_temporal_halves_split_each_bot():
    bots = [
        {"label": "a", "X": np.arange(10, dtype=float).reshape(5, 2)},
        {"label": "b", "X": np.arange(6, dtype=float).reshape(3, 2)},
    ]
    half1, half2 = v3.temporal_halves(bots)
    # Per-bot floor halves: 2+1 frames in half-1, 3+2 in half-2.
    assert half1.shape == (3, 2)
    assert half2.shape == (5, 2)
    assert half2[0].tolist() == [4.0, 5.0]  # bot a frame index 2 onwards
    assert half1[-1].tolist() == [0.0, 1.0]  # b starts after a's half-1


def test_gate_a_recovers_obvious_codebook():
    rng = np.random.default_rng(0)
    # Alternate 5-frame low/high blocks so EACH temporal half (40 frames)
    # contains both clusters; half-1 and half-2 share the distribution.
    def interleaved_bot():
        blocks = []
        for i in range(16):
            centre = -5.0 if i % 2 == 0 else 5.0
            blocks.append(rng.normal(centre, 0.1, (5, 2)))
        return np.vstack(blocks)

    bots = [
        {"label": "a", "X": interleaved_bot()},
        {"label": "b", "X": interleaved_bot()},
    ]
    codebook = v3.fit_full_codebook(bots, k=2)
    result = v3.gate_a(bots, codebook, k=2)
    assert result["ari"] == pytest.approx(1.0)
    assert result["n_half1"] == 80
    assert result["n_half2"] == 80
    # Non-degenerate: both labellings of half-2 must use both clusters
    # (40 frames per cluster per bot), not collapse to a single label.
    for key in ("labels_a_half2", "labels_b_half2"):
        sizes = np.bincount(result[key], minlength=2)
        assert sizes.tolist() == [40, 40] or sizes.tolist() == [40, 40][::-1]
        assert (sizes > 0).all()


def test_missing_npz_recorded_against_frozen_denominator(tmp_path):
    rng = np.random.default_rng(0)
    np.savez(
        tmp_path / "xenobot_series_01.npz",
        traces=rng.normal(0, 1, (3, 20)),
    )
    bots, errors = v3.load_bot_features(tmp_path)
    assert [b["label"] for b in bots] == ["01"]
    assert v3.EXPECTED_N_BOTS == 28
    assert len(bots) + len(errors) == v3.EXPECTED_N_BOTS
    missing = {e["label"] for e in errors}
    assert missing == set(v3.EXPECTED_LABELS) - {"01"}
    assert all("missing" in e["error"] for e in errors)
