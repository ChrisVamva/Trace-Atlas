"""Tests for the xenobot calcium pipeline (per-cell band states, mode A)."""

import numpy as np
import pytest

from trace_atlas.calcium import (
    band_indices,
    exemplar_cell,
    kernel_distance,
    kernel_from_counts,
    occupancy,
    pooled_sampled_counts,
    tertile_thresholds,
    transition_counts,
)

# 3 cells x 5 frames, hand-checked throughout.
TRACES = np.array(
    [
        [-2.0, -1.0, 0.0, 1.0, 2.0],
        [0.1, 0.2, 0.3, 0.4, 0.4],
        [2.0, 2.0, -2.0, -2.0, 0.0],
    ]
)


def test_tertile_thresholds_split_pooled_values_in_thirds():
    values = np.arange(12, dtype=float)  # 0..11, tertiles at 11/3 and 22/3
    t1, t2 = tertile_thresholds(values)
    np.testing.assert_allclose([t1, t2], [11 / 3, 22 / 3])


def test_band_indices_with_explicit_thresholds():
    bands = band_indices(TRACES, thresholds=(-0.5, 0.5))
    np.testing.assert_array_equal(
        bands,
        [
            [0, 0, 1, 2, 2],
            [1, 1, 1, 1, 1],
            [2, 2, 0, 0, 1],
        ],
    )


def test_band_indices_default_thresholds_are_tertiles():
    bands = band_indices(TRACES)
    # Tertiles of the 15 pooled values put ~5 in each band.
    occ = occupancy(bands)
    np.testing.assert_allclose(occ.sum(), 1.0)
    assert occ.min() > 0.2


def test_transition_counts_pool_over_cells():
    bands = band_indices(TRACES, thresholds=(-0.5, 0.5))
    counts = transition_counts(bands)
    # cell0: 0->0,0->1,1->2,2->2 ; cell1: 1->1 x4 ; cell2: 2->2,2->0,0->0,0->1
    np.testing.assert_array_equal(
        counts,
        [
            [2, 2, 0],
            [0, 4, 1],
            [1, 0, 2],
        ],
    )


def test_transition_counts_lag2_hand_checked():
    # 2 cells x 6 frames; lag-2 pairs hand-checked:
    # row0: 0->2, 1->0, 2->1, 0->2 ; row1: 2->1, 2->0, 1->0, 0->1
    bands = np.array(
        [
            [0, 1, 2, 0, 1, 2],
            [2, 2, 1, 0, 0, 1],
        ]
    )
    counts = transition_counts(bands, lag=2)
    np.testing.assert_array_equal(
        counts,
        [
            [0, 1, 2],
            [2, 0, 0],
            [1, 2, 0],
        ],
    )


def test_transition_counts_lag1_is_default():
    bands = np.array([[0, 1, 2, 0]])
    np.testing.assert_array_equal(
        transition_counts(bands), transition_counts(bands, lag=1)
    )


@pytest.mark.parametrize("lag", [0, -1])
def test_transition_counts_rejects_nonpositive_lag(lag):
    bands = np.array([[0, 1, 2, 0, 1, 2]])
    with pytest.raises(ValueError):
        transition_counts(bands, lag=lag)


@pytest.mark.parametrize("lag", [6, 7])
def test_transition_counts_rejects_lag_at_or_beyond_n_frames(lag):
    bands = np.array([[0, 1, 2, 0, 1, 2]])  # 6 frames, shape[1]=6
    with pytest.raises(ValueError):
        transition_counts(bands, lag=lag)


def test_kernel_distance_zero_on_identical_and_symmetric():
    a = np.array([[0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [0.2, 0.3, 0.5]])
    b = np.array([[0.0, 0.5, 0.5], [0.0, 0.5, 0.5], [0.2, 0.8, 0.0]])
    assert kernel_distance(a, a) == 0.0
    assert kernel_distance(a, b) == pytest.approx(kernel_distance(b, a))
    # L1 over all entries: row0 1.0 + row1 1.0 + row2 1.0
    assert kernel_distance(a, b) == pytest.approx(3.0)


def test_kernel_from_counts_row_normalises():
    counts = np.array([[2, 2, 0], [0, 4, 1], [1, 0, 2]])
    kernel = kernel_from_counts(counts)
    np.testing.assert_allclose(kernel.sum(axis=1), np.ones(3))
    np.testing.assert_allclose(kernel[1], [0.0, 0.8, 0.2])


def test_kernel_from_counts_rejects_empty_row():
    with pytest.raises(ValueError):
        kernel_from_counts(np.array([[1, 0], [0, 0]]))


def test_exemplar_cell_is_most_transition_rich():
    bands = band_indices(TRACES, thresholds=(-0.5, 0.5))
    # changes: cell0=2, cell1=0, cell2=2 -> tie broken to lowest index
    assert exemplar_cell(bands) == 0


def test_pooled_sampled_counts_delete_hidden_per_cell():
    # Bands per cell; visible {0,1}: cell0 0,2,0 -> 0,0 counts 0->0 once
    # (excursion through hidden 2 becomes a direct 0->0 in the window);
    # cell1 1,2,1 -> 1,1 counts 1->1 once.
    bands = np.array([[0, 2, 0], [1, 2, 1]])
    counts = pooled_sampled_counts(bands, [0, 1])
    np.testing.assert_array_equal(counts, [[1, 0], [0, 1]])


def test_occupancy_fractions():
    bands = np.array([[0, 0, 1, 2]])
    np.testing.assert_allclose(occupancy(bands), [0.5, 0.25, 0.25])
