"""Microstates: per-frame features -> cluster labels -> lagged kernel.

Consumes a frames x features matrix ``X`` (Task 2's invariant collective
features, or raw cells with ``mode="pca"``) and produces one microstate
label per frame plus the lagged transition kernel over those labels.

All clustering randomness comes from ``numpy`` ``default_rng(seed)``;
``kmeans_labels`` is seeded Lloyd's algorithm with k-means++ init, best
of ``n_init`` restarts by inertia. numpy only — no sklearn.
"""

from __future__ import annotations

import numpy as np

from trace_atlas.calcium import kernel_from_counts
from trace_atlas.kernel import validate_kernel


def standardise(X: np.ndarray) -> np.ndarray:
    """Column z-score (population std); zero-variance column -> zeros."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2D frames x features matrix")
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    out = np.zeros_like(X)
    np.divide(X - mu, sd, out=out, where=sd > 0)
    return out


def pca_reduce(
    X: np.ndarray, n_components: int
) -> tuple[np.ndarray, np.ndarray]:
    """PCA scores via SVD of the column-centred matrix.

    Returns ``(scores, components)`` with shapes ``(n_frames,
    n_components)`` and ``(n_components, n_features)``; component rows
    are orthonormal, sign-fixed so the largest-|loading| entry is
    positive. ``scores @ components + X.mean(0)`` reconstructs ``X``
    when ``n_components`` spans the data.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X must be a non-empty 2D frames x features matrix")
    max_components = min(X.shape)
    if n_components < 1 or n_components > max_components:
        raise ValueError(
            f"n_components={n_components} out of range "
            f"[1, {max_components}] for X shape {X.shape}"
        )
    centred = X - X.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    components = vt[:n_components].copy()
    # Deterministic sign: largest-|loading| entry of each component > 0.
    pivot = np.argmax(np.abs(components), axis=1)
    signs = np.sign(components[np.arange(n_components), pivot])
    signs[signs == 0] = 1.0
    components *= signs[:, None]
    scores = centred @ components.T
    return scores, components


def _check_k(k: int, n_frames: int) -> None:
    if k < 2:
        raise ValueError(f"k={k} too small: need k >= 2")
    if k > n_frames // 10:
        raise ValueError(
            f"k={k} too large for n_frames={n_frames} "
            f"(k must be <= n_frames // 10 = {n_frames // 10})"
        )


def _kmeans_plusplus(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = X.shape[0]
    centres = np.empty((k, X.shape[1]))
    centres[0] = X[int(rng.integers(n))]
    closest_sq = ((X - centres[0]) ** 2).sum(axis=1)
    for j in range(1, k):
        total = closest_sq.sum()
        if total > 0:
            pick = int(rng.choice(n, p=closest_sq / total))
        else:  # every point coincides with a chosen centre
            pick = int(rng.integers(n))
        centres[j] = X[pick]
        closest_sq = np.minimum(closest_sq, ((X - centres[j]) ** 2).sum(axis=1))
    return centres


def _lloyd(X: np.ndarray, centres: np.ndarray, max_iter: int = 300):
    labels = np.full(X.shape[0], -1)
    for _ in range(max_iter):
        dists_sq = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        new_labels = np.argmin(dists_sq, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(len(centres)):
            members = X[labels == j]
            if len(members):  # empty cluster keeps its centre; judged later
                centres[j] = members.mean(axis=0)
    dists_sq = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    labels = np.argmin(dists_sq, axis=1)
    inertia = float(dists_sq[np.arange(len(X)), labels].sum())
    return labels, centres, inertia


def kmeans_labels(
    X: np.ndarray, k: int, seed: int = 0, n_init: int = 4
) -> np.ndarray:
    """Seeded k-means (Lloyd + k-means++ init, best of ``n_init``).

    Deterministic for a given ``seed``. Raises ``ValueError`` for
    ``k < 2``, ``k > n_frames // 10``, or when every restart converges
    with an empty cluster.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X must be a non-empty 2D frames x features matrix")
    _check_k(k, X.shape[0])
    if n_init < 1:
        raise ValueError(f"n_init={n_init} must be >= 1")

    rng = np.random.default_rng(seed)
    best = None
    empty_counts = []
    for _ in range(n_init):
        centres = _kmeans_plusplus(X, k, rng)
        labels, _, inertia = _lloyd(X, centres)
        sizes = np.bincount(labels, minlength=k)
        empty_counts.append(int((sizes == 0).sum()))
        if sizes.min() == 0:
            continue
        if best is None or inertia < best[0]:
            best = (inertia, labels)
    if best is None:
        raise ValueError(
            f"empty cluster after convergence: k={k} on n_frames="
            f"{X.shape[0]} points left {empty_counts} empty cluster(s) "
            "per restart; no restart populated all clusters"
        )
    return best[1]


def microstate_kernel(
    labels: np.ndarray, k: int, lag: int
) -> tuple[np.ndarray, np.ndarray]:
    """Lagged microstate``(kernel, counts)`` over a single label sequence.

    Counts pairs ``labels[:-lag] -> labels[lag:]`` (the same lag logic
    as ``calcium.transition_counts``, over one sequence instead of
    pooled rows); the kernel row-normalises them. Guards mirror
    ``kmeans_labels``: ``k < 2`` or ``k > n_frames // 10`` raises, as
    does a state in ``[0, k)`` that never occurs (empty cluster) or
    has no outgoing lagged pair.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("labels must be a non-empty 1D per-frame sequence")
    _check_k(k, labels.size)
    if lag < 1:
        raise ValueError(f"lag={lag} must be >= 1")
    if lag >= labels.size:
        raise ValueError(f"lag={lag} must be < n_frames={labels.size}")
    if labels.min() < 0 or labels.max() >= k:
        raise ValueError(
            f"labels out of range [0, {k}): "
            f"min={labels.min()}, max={labels.max()}"
        )
    present = np.bincount(labels, minlength=k)
    if (present == 0).any():
        empty = np.flatnonzero(present == 0).tolist()
        raise ValueError(
            f"empty cluster: state(s) {empty} of k={k} never occur "
            f"in n_frames={labels.size}"
        )
    counts = np.zeros((k, k), dtype=int)
    np.add.at(counts, (labels[:-lag], labels[lag:]), 1)
    totals = counts.sum(axis=1)
    if (totals == 0).any():
        stranded = np.flatnonzero(totals == 0).tolist()
        raise ValueError(
            f"state(s) {stranded} have no outgoing lag={lag} pairs "
            f"(occur only in the last {lag} frame(s))"
        )
    kernel = validate_kernel(kernel_from_counts(counts))
    return kernel, counts
