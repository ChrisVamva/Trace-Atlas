"""Tests for microstate features, PCA, k-means and the lagged kernel."""

import numpy as np
import pytest

from trace_atlas.microstates import (
    kmeans_labels,
    microstate_kernel,
    pca_reduce,
    standardise,
)


def _blobs(n_per_blob=100, seed=7):
    rng = np.random.default_rng(seed)
    a = rng.normal(loc=[-5.0, -5.0], scale=0.5, size=(n_per_blob, 2))
    b = rng.normal(loc=[5.0, 5.0], scale=0.5, size=(n_per_blob, 2))
    X = np.vstack([a, b])
    truth = np.array([0] * n_per_blob + [1] * n_per_blob)
    return X, truth


def _pairwise_agreement(labels, truth):
    """Fraction of pairs whose co-membership agrees (permutation-free)."""
    agree = (labels[:, None] == labels[None, :]) == (truth[:, None] == truth[None, :])
    n = len(labels)
    return agree[np.triu_indices(n, k=1)].mean()


# --- standardise ----------------------------------------------------------


def test_standardise_column_zscore_hand_checked():
    X = np.array([[1.0, 10.0], [2.0, 10.0], [3.0, 10.0], [4.0, 10.0]])
    got = standardise(X)
    # Column 0: mean 2.5, population std sqrt(1.25).
    np.testing.assert_allclose(got[:, 0], (X[:, 0] - 2.5) / np.sqrt(1.25))


def test_standardise_zero_variance_column_becomes_zeros():
    X = np.array([[1.0, 7.0], [2.0, 7.0], [3.0, 7.0]])
    got = standardise(X)
    np.testing.assert_allclose(got[:, 1], [0.0, 0.0, 0.0])
    assert np.isfinite(got).all()


# --- pca_reduce -----------------------------------------------------------


def test_pca_reduce_recovers_line_and_orthonormal_components():
    rng = np.random.default_rng(3)
    direction = np.array([1.0, 2.0]) / np.sqrt(5.0)
    t = rng.normal(size=200) * 3.0
    X = np.outer(t, direction) + rng.normal(scale=0.01, size=(200, 2))
    scores, components = pca_reduce(X, 1)
    assert scores.shape == (200, 1)
    assert components.shape == (1, 2)
    np.testing.assert_allclose(np.linalg.norm(components, axis=1), [1.0], atol=1e-10)
    # First PC direction (up to sign) is the line direction.
    np.testing.assert_allclose(np.abs(components[0]), direction, atol=0.05)
    # Scores are the projections of centred X onto the component.
    centred = X - X.mean(axis=0)
    np.testing.assert_allclose(scores[:, 0], centred @ components[0], atol=1e-10)


def test_pca_reduce_full_reconstruction():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(50, 4))
    scores, components = pca_reduce(X, 4)
    reconstructed = scores @ components + X.mean(axis=0)
    np.testing.assert_allclose(reconstructed, X, atol=1e-10)


def test_pca_reduce_rejects_bad_n_components():
    X = np.ones((10, 3))
    with pytest.raises(ValueError):
        pca_reduce(X, 0)
    with pytest.raises(ValueError):
        pca_reduce(X, 4)


# --- kmeans_labels --------------------------------------------------------


def test_kmeans_recovers_well_separated_blobs_up_to_permutation():
    X, truth = _blobs()
    labels = kmeans_labels(X, k=2, seed=0)
    assert _pairwise_agreement(labels, truth) >= 0.95


def test_kmeans_same_seed_identical_labels():
    X, _ = _blobs()
    first = kmeans_labels(X, k=2, seed=42)
    second = kmeans_labels(X, k=2, seed=42)
    np.testing.assert_array_equal(first, second)


def test_kmeans_k_too_small_raises():
    X, _ = _blobs(n_per_blob=10)
    with pytest.raises(ValueError, match="k=1"):
        kmeans_labels(X, k=1)


def test_kmeans_k_too_large_raises():
    X, _ = _blobs(n_per_blob=10)  # 20 frames -> max k = 20 // 10 = 2
    with pytest.raises(ValueError, match="k=3"):
        kmeans_labels(X, k=3)


def test_kmeans_empty_cluster_raises():
    # All points identical: only one cluster can ever be populated.
    X = np.ones((20, 2))
    with pytest.raises(ValueError, match="empty cluster"):
        kmeans_labels(X, k=2, seed=0)


# --- microstate_kernel ----------------------------------------------------

LABELS = np.array([0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0])


def test_microstate_kernel_lag1_hand_checked():
    kernel, counts = microstate_kernel(LABELS, k=2, lag=1)
    # Pairs: 0->0 x4, 0->1 x5, 1->0 x5, 1->1 x5.
    np.testing.assert_array_equal(counts, [[4, 5], [5, 5]])
    np.testing.assert_allclose(kernel, [[4 / 9, 5 / 9], [0.5, 0.5]])
    np.testing.assert_allclose(kernel.sum(axis=1), [1.0, 1.0])


def test_microstate_kernel_lag2_hand_checked():
    kernel, counts = microstate_kernel(LABELS, k=2, lag=2)
    # labels[:-2] -> labels[2:]: count by hand.
    expected = np.zeros((2, 2), dtype=int)
    np.add.at(expected, (LABELS[:-2], LABELS[2:]), 1)
    np.testing.assert_array_equal(counts, expected)
    np.testing.assert_allclose(kernel.sum(axis=1), [1.0, 1.0])


def test_microstate_kernel_rejects_bad_lag():
    with pytest.raises(ValueError, match="lag"):
        microstate_kernel(LABELS, k=2, lag=0)
    with pytest.raises(ValueError, match="lag"):
        microstate_kernel(LABELS, k=2, lag=len(LABELS))


def test_microstate_kernel_rejects_missing_state():
    labels = np.array([0, 1] * 20)  # n=40, so k=3 passes the size guard
    with pytest.raises(ValueError, match="empty"):
        microstate_kernel(labels, k=3, lag=1)
