"""Tests against the worked examples in Hoffman, Prakash & Chattopadhyay
(2025), "Traces of Consciousness" — the numeric contract for Trace Atlas."""

import numpy as np
import pytest

from trace_atlas.kernel import (
    sampled_trace,
    schur_trace,
    stationary_distribution,
)

# Paper eq. (8): Q_rgb over {red, green, blue}
Q_RGB = np.array(
    [
        [0.2, 0.3, 0.5],
        [0.5, 0.1, 0.4],
        [0.4, 0.5, 0.1],
    ]
)

# Paper eq. (13)
Q3 = np.array(
    [
        [0.3, 0.2, 0.5],
        [0.5, 0.3, 0.2],
        [0.3, 0.3, 0.4],
    ]
)


def test_paper_rgb_trace_row_one_matches_published_values():
    # Paper eq. (9), row 1 (red): .4222/.5778 — agrees with eq. 12.
    got = schur_trace(Q_RGB, [0, 1])
    np.testing.assert_allclose(got[0], [0.4222, 0.5778], atol=1e-3)


def test_paper_rgb_trace_row_two_discrepancy_documented():
    # Paper eq. (9) prints row 2 (green) as .7071/.2929, but that is
    # inconsistent with the paper's own eq. (8) matrix and eq. (12)
    # formula: a + b(I-c)^-1 d = [.5,.1] + .4/.9*[.4,.5]
    # = [.6778, .3222]. Glyph-level extraction of the PDF confirms both
    # matrices as transcribed here. Assert the verified value.
    got = schur_trace(Q_RGB, [0, 1])
    np.testing.assert_allclose(got[1], [0.6778, 0.3222], atol=1e-3)


def test_paper_second_example_trace():
    # Paper eq. (14): trace of Q on states {1, 2}
    got = schur_trace(Q3, [0, 1])
    expected = np.array([[0.55, 0.45], [0.6, 0.4]])
    np.testing.assert_allclose(got, expected, atol=1e-9)


def test_trace_on_all_states_returns_kernel_unchanged():
    np.testing.assert_allclose(schur_trace(Q_RGB, [0, 1, 2]), Q_RGB)


def test_trace_rows_sum_to_one():
    got = schur_trace(Q_RGB, [2, 0])
    np.testing.assert_allclose(got.sum(axis=1), np.ones(2))


def test_empty_visible_subset_rejected():
    with pytest.raises(ValueError):
        schur_trace(Q_RGB, [])


def test_non_stochastic_kernel_rejected():
    bad = np.array([[0.5, 0.6], [0.1, 0.9]])
    with pytest.raises(ValueError):
        schur_trace(bad, [0])


def test_sampled_trace_deletes_hidden_states_then_counts():
    # Run over {0,1,2}; visible {0,1} -> subsequence 0,0,1,1
    run = [0, 2, 0, 1, 2, 2, 1]
    probs, counts = sampled_trace(run, [0, 1], n_states=3)
    np.testing.assert_allclose(probs, [[0.5, 0.5], [0.0, 1.0]])
    np.testing.assert_array_equal(counts, [[1, 1], [0, 1]])


def test_sampled_trace_unvisited_row_is_nan_not_zero():
    probs, counts = sampled_trace([0, 0, 0], [0, 1], n_states=3)
    assert np.isnan(probs[1]).all()
    np.testing.assert_allclose(probs[0], [1.0, 0.0])


def test_stationary_distribution_is_fixed_point():
    mu = stationary_distribution(Q3)
    np.testing.assert_allclose(mu @ Q3, mu, atol=1e-10)
    np.testing.assert_allclose(mu.sum(), 1.0)


def test_trace_stationary_is_normalised_restriction():
    mu = stationary_distribution(Q3)
    restricted = mu[[0, 1]] / mu[[0, 1]].sum()
    got = stationary_distribution(schur_trace(Q3, [0, 1]))
    np.testing.assert_allclose(got, restricted, atol=1e-8)
