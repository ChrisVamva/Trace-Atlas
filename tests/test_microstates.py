"""Tests for microstate features, PCA, k-means and the lagged kernel."""

import numpy as np
import pytest

from trace_atlas.microstates import (
    adjusted_rand_index,
    assign_codebook,
    chapman_kolmogorov_error,
    fit_codebook,
    kmeans_labels,
    lump_kernel,
    macrostates,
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


# --- macrostates ----------------------------------------------------------


def _block_kernel():
    """4 states in 2 blocks {0,1} / {2,3} with weak 0.04 cross-coupling."""
    P = np.full((4, 4), 0.02)
    P[:2, :2] = 0.48
    P[2:, 2:] = 0.48
    return P


def test_macrostates_lumps_block_kernel_into_its_blocks():
    truth = np.array([0, 0, 1, 1])
    got = macrostates(_block_kernel(), n_macro=2)
    assert _pairwise_agreement(got, truth) == 1.0
    assert sorted(np.bincount(got).tolist()) == [2, 2]


def test_macrostates_rejects_bad_n_macro():
    P = _block_kernel()
    with pytest.raises(ValueError, match="n_macro"):
        macrostates(P, n_macro=1)
    with pytest.raises(ValueError, match="n_macro"):
        macrostates(P, n_macro=5)


def test_macrostates_same_seed_identical():
    P = _block_kernel()
    np.testing.assert_array_equal(macrostates(P, 2), macrostates(P, 2))


# --- chapman_kolmogorov_error --------------------------------------------


def test_chapman_kolmogorov_error_exact_on_markov_kernel_powers():
    rng = np.random.default_rng(0)
    P = rng.random((4, 4))
    P /= P.sum(axis=1, keepdims=True)
    assert chapman_kolmogorov_error(P, P @ P, 2) == pytest.approx(0.0, abs=1e-12)


def test_chapman_kolmogorov_error_small_for_simulated_markov_chain():
    P_true = np.array(
        [
            [0.70, 0.10, 0.10, 0.10],
            [0.10, 0.70, 0.10, 0.10],
            [0.10, 0.10, 0.70, 0.10],
            [0.10, 0.10, 0.10, 0.70],
        ]
    )
    rng = np.random.default_rng(42)
    n_steps = 20_000
    labels = np.empty(n_steps, dtype=int)
    labels[0] = 0
    cumulative = np.cumsum(P_true, axis=1)
    for t in range(1, n_steps):
        labels[t] = int(np.searchsorted(cumulative[labels[t - 1]], rng.random()))
    P1, _ = microstate_kernel(labels, k=4, lag=1)
    P2, _ = microstate_kernel(labels, k=4, lag=2)
    assert chapman_kolmogorov_error(P1, P2, 2) < 0.05


def test_chapman_kolmogorov_error_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="shape"):
        chapman_kolmogorov_error(np.eye(2), np.eye(3), 2)


# --- adjusted_rand_index ---------------------------------------------------


def test_adjusted_rand_index_identical_and_permuted_is_one():
    a = np.array([0, 0, 1, 1, 2, 2, 0, 1])
    assert adjusted_rand_index(a, a) == 1.0
    permuted = np.array([2, 2, 0, 0, 1, 1, 2, 0])  # relabel only
    assert adjusted_rand_index(a, permuted) == 1.0


# --- codebook -----------------------------------------------------------------


def test_fit_codebook_keys_shapes_and_stored_standardisation():
    X, _ = _blobs()
    book = fit_codebook(X, k=2, seed=0)
    assert set(book) == {"centroids", "mean", "sd"}
    np.testing.assert_allclose(book["mean"], X.mean(axis=0))
    np.testing.assert_allclose(book["sd"], X.std(axis=0))
    assert book["centroids"].shape == (2, 2)


def test_assign_codebook_recovers_obvious_clusters():
    X, truth = _blobs()
    book = fit_codebook(X, k=2, seed=0)
    labels = assign_codebook(X, book)
    assert labels.shape == (len(X),)
    assert _pairwise_agreement(labels, truth) >= 0.95
    # Fresh points near each raw blob centre get that blob's label.
    fresh = np.array([[-5.0, -5.0], [5.0, 5.0]])
    got = assign_codebook(fresh, book)
    assert got[0] != got[1]
    assert _pairwise_agreement(
        np.concatenate([[got[0]], labels[:50]]), np.zeros(51, dtype=int)
    ) == 1.0
    assert _pairwise_agreement(
        np.concatenate([[got[1]], labels[100:150]]), np.zeros(51, dtype=int)
    ) == 1.0


def test_fit_codebook_same_seed_identical_centroids():
    X, _ = _blobs()
    first = fit_codebook(X, k=2, seed=0)
    second = fit_codebook(X, k=2, seed=0)
    np.testing.assert_array_equal(first["centroids"], second["centroids"])
    np.testing.assert_array_equal(first["mean"], second["mean"])
    np.testing.assert_array_equal(first["sd"], second["sd"])


def test_assign_codebook_zero_variance_column_stays_finite():
    X, _ = _blobs()
    X3 = np.column_stack([X, np.full(len(X), 3.0)])
    book = fit_codebook(X3, k=2, seed=0)
    assert book["sd"][2] == 0.0
    labels = assign_codebook(X3, book)
    assert labels.shape == (len(X),)
    assert np.isfinite(book["centroids"]).all()


# --- lump_kernel ---------------------------------------------------------------


def test_lump_kernel_identity_macros_recover_kernel():
    P = _block_kernel()
    stationary = np.full(4, 0.25)
    np.testing.assert_allclose(
        lump_kernel(P, np.array([0, 1, 2, 3]), stationary), P
    )


def test_lump_kernel_stationary_weighted_hand_checked():
    # Macros A={0,1}, B={2,3}; pi=[0.6,0.2,0.1,0.1].
    # Q_A = (0.6*row0 + 0.2*row1)/0.8 -> A: (0.6*1 + 0.2*0)/0.8 = 0.75, B: 0.25
    # Q_B = (0.1*row2 + 0.1*row3)/0.2 -> A: 0, B: 1
    P = np.array(
        [
            [0.5, 0.5, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    stationary = np.array([0.6, 0.2, 0.1, 0.1])
    np.testing.assert_allclose(
        lump_kernel(P, np.array([0, 0, 1, 1]), stationary),
        [[0.75, 0.25], [0.0, 1.0]],
    )


def test_lump_kernel_zero_mass_macro_raises():
    P = _block_kernel()
    with pytest.raises(ValueError, match="zero stationary mass"):
        lump_kernel(P, np.array([0, 0, 1, 1]), np.array([0.0, 0.0, 0.5, 0.5]))


def test_adjusted_rand_index_independent_labellings_near_zero():
    rng = np.random.default_rng(123)
    a = np.array([0] * 100 + [1] * 100)
    b = rng.permuted(a)
    assert abs(adjusted_rand_index(a, b)) < 0.1
