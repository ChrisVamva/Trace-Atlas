"""Tests for scripts/v4_analysis.py importable helpers (Task 2)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "v4_analysis", ROOT / "scripts" / "v4_analysis.py"
)
v4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v4)


def test_pooled_counts_never_cross_bot_boundary():
    counts = v4.pooled_counts([np.array([0, 1]), np.array([1, 0])], k=2, lag=1)
    assert counts.tolist() == [[0, 1], [1, 0]]


def test_pooled_kernel_rows_sum_to_one():
    kernel, counts = v4.pooled_kernel(
        [np.array([0, 1, 0, 1]), np.array([1, 1, 0])], k=2, lag=1
    )
    assert kernel.tolist() == [[0.0, 1.0], [2 / 3, 1 / 3]]
    assert counts.tolist() == [[0, 2], [2, 1]]


def test_pooled_kernel_never_decoded_state_is_zero_row_not_raise():
    # A pooled state never decoded: zero row kept, recorded as degenerate.
    kernel, counts = v4.pooled_kernel([np.array([0, 0, 0])], k=2, lag=1)
    assert kernel.tolist() == [[1.0, 0.0], [0.0, 0.0]]
    assert v4.degenerate_states(counts) == [1]


def test_gate_c_degenerate_state_fails_without_crash():
    result = v4.gate_c([np.array([0, 0, 0, 0])], tau=1, k=2)
    assert np.isnan(result["ck"])
    assert result["degenerate_states"] == [1]


def test_gate_c_markov_chain_small_error():
    # Deterministic alternating chain is exactly Markov at lag 1/2 up to
    # boundary counts, so CK must be far below the 0.15 gate.
    labels = [np.array([0, 1] * 50), np.array([1, 0] * 50)]
    result = v4.gate_c(labels, tau=1, k=2)
    assert result["ck"] < v4.G_C_THRESHOLD
    assert result["degenerate_states"] == []


def test_temporal_half_sequences_split_each_bot():
    bots = [
        {"label": "a", "X": np.arange(10, dtype=float).reshape(5, 2)},
        {"label": "b", "X": np.arange(6, dtype=float).reshape(3, 2)},
    ]
    half1, half2 = v4.temporal_half_sequences(bots)
    assert [X.shape for X in half1] == [(2, 2), (1, 2)]
    assert [X.shape for X in half2] == [(3, 2), (2, 2)]
    assert half2[0][0].tolist() == [4.0, 5.0]


def test_gate_a_recovers_obvious_regimes():
    # Two-well separated block sequences: every temporal half of every
    # bot contains both regimes, so half-1 model B must agree with full
    # model A on half-2 (ARI 1.0), non-degenerately.
    rng = np.random.default_rng(0)

    def bot():
        blocks = []
        for i in range(16):
            centre = -5.0 if i % 2 == 0 else 5.0
            blocks.append(rng.normal(centre, 0.1, (10, 5)))
        return np.vstack(blocks)

    bots = [{"label": "a", "X": bot()}, {"label": "b", "X": bot()}]
    model_a, mean_a, sd_a = v4.fit_full_hmm(bots)
    result = v4.gate_a(bots, model_a, mean_a, sd_a, k=4)
    assert result["ari"] == pytest.approx(1.0)
    assert result["n_half1"] == 160
    assert result["n_half2"] == 160
    for key in ("labels_a_half2", "labels_b_half2"):
        sizes = np.bincount(result[key], minlength=4)
        assert (sizes > 0).sum() >= 2  # not collapsed to a single label


def test_missing_npz_recorded_against_frozen_denominator(tmp_path):
    rng = np.random.default_rng(0)
    np.savez(
        tmp_path / "xenobot_series_01.npz",
        traces=rng.normal(0, 1, (3, 20)),
    )
    bots, errors = v4.load_bot_features(tmp_path)
    assert [b["label"] for b in bots] == ["01"]
    assert v4.EXPECTED_N_BOTS == 28
    assert len(bots) + len(errors) == v4.EXPECTED_N_BOTS
    missing = {e["label"] for e in errors}
    assert missing == set(v4.EXPECTED_LABELS) - {"01"}
    assert all("missing" in e["error"] for e in errors)
