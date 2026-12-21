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


def _best_kmeans(
    X: np.ndarray, k: int, rng: np.random.Generator, n_init: int
) -> np.ndarray:
    """Best of ``n_init`` seeded restarts by inertia (non-empty clusters only)."""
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

    return _best_kmeans(X, k, np.random.default_rng(seed), n_init)


def _standardise_with(X: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    out = np.zeros_like(X)
    np.divide(X - mean, sd, out=out, where=sd > 0)
    return out


def fit_codebook(
    X: np.ndarray, k: int = 6, seed: int = 0, n_init: int = 8
) -> dict[str, np.ndarray]:
    """Fit a shared codebook: standardise ``X``, then seeded k-means.

    Returns ``{"centroids", "mean", "sd"}`` — centroids in the
    standardised space, with the standardisation parameters fit on
    ``X`` itself so ``assign_codebook`` can reuse them on other data.
    Deterministic for a given ``seed``; same guards as
    ``kmeans_labels``.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X must be a non-empty 2D frames x features matrix")
    mean = X.mean(axis=0)
    sd = X.std(axis=0)
    Z = _standardise_with(X, mean, sd)
    labels = kmeans_labels(Z, k=k, seed=seed, n_init=n_init)
    centroids = np.array([Z[labels == j].mean(axis=0) for j in range(k)])
    return {"centroids": centroids, "mean": mean, "sd": sd}


def assign_codebook(X: np.ndarray, codebook: dict[str, np.ndarray]) -> np.ndarray:
    """Nearest-centroid codebook label per row of ``X``.

    Rows are standardised with the codebook's stored ``mean``/``sd``
    (zero-variance columns map to 0, as in ``standardise``), then
    assigned to the nearest centroid by squared Euclidean distance.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X must be a non-empty 2D frames x features matrix")
    mean = np.asarray(codebook["mean"], dtype=float)
    sd = np.asarray(codebook["sd"], dtype=float)
    centroids = np.asarray(codebook["centroids"], dtype=float)
    if X.shape[1] != mean.shape[0] or centroids.shape[1:] != mean.shape:
        raise ValueError(
            f"shape mismatch: X has {X.shape[1]} features, codebook "
            f"mean/sd shape {mean.shape}, centroids shape {centroids.shape}"
        )
    Z = _standardise_with(X, mean, sd)
    dists_sq = ((Z[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(dists_sq, axis=1)


def lump_kernel(
    kernel: np.ndarray, macros: np.ndarray, stationary: np.ndarray
) -> np.ndarray:
    """Coarse-grain ``kernel`` to macrostates, stationary-weighted.

    ``Q_AB = sum_{i in A} pi_i * sum_{j in B} P_ij / pi_A``, with
    ``pi`` the supplied stationary distribution (e.g. from
    ``stationary_distribution``) and ``pi_A`` its macrostate mass.
    Identity macrostates recover ``kernel`` exactly.
    """
    P = validate_kernel(np.asarray(kernel, dtype=float))
    macros = np.asarray(macros)
    pi = np.asarray(stationary, dtype=float)
    if macros.ndim != 1 or macros.shape[0] != P.shape[0]:
        raise ValueError(
            f"shape mismatch: macros shape {macros.shape} for a "
            f"{P.shape[0]}x{P.shape[0]} kernel"
        )
    if pi.shape != (P.shape[0],) or not np.isfinite(pi).all() or (pi < 0).any():
        raise ValueError(
            f"stationary must be a finite non-negative ({P.shape[0]},) "
            f"vector, got shape {pi.shape}"
        )
    if macros.min() < 0:
        raise ValueError(f"macros must be non-negative, got min={macros.min()}")
    n_macro = int(macros.max()) + 1
    Q = np.zeros((n_macro, n_macro))
    for a in range(n_macro):
        rows = np.flatnonzero(macros == a)
        mass = pi[rows].sum()
        if mass <= 0:
            raise ValueError(f"macrostate {a} has zero stationary mass")
        for b in range(n_macro):
            cols = np.flatnonzero(macros == b)
            Q[a, b] = float(pi[rows] @ P[np.ix_(rows, cols)].sum(axis=1) / mass)
    return Q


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


def macrostates(P: np.ndarray, n_macro: int, seed: int = 0) -> np.ndarray:
    """Spectral lumping of a microstate kernel into ``n_macro`` macrostates.

    Takes the top ``n_macro`` right eigenvectors of ``P`` by
    ``|eigenvalue|`` (complex-conjugate pairs contribute their real and
    imaginary parts once), excluding the trivial eigenvector whose
    eigenvalue is closest to 1 (the constant eigenvector; the PCCA
    caveat is that with a near-degenerate spectrum this exclusion is
    the step that decides which slow modes define the neighbourhoods).
    Microstates are clustered in that embedding with the seeded
    k-means machinery of this module (fixed ``seed``); the returned
    array gives one macrostate id in ``[0, n_macro)`` per microstate.

    The frame-count guard of ``kmeans_labels`` does not apply here:
    the points clustered are the ``k`` microstates themselves, so
    ``n_macro`` may exceed ``k // 10``.
    """
    P = validate_kernel(np.asarray(P, dtype=float))
    k = P.shape[0]
    if n_macro < 2 or n_macro > k:
        raise ValueError(
            f"n_macro={n_macro} out of range [2, {k}] for a {k}x{k} kernel"
        )
    eigvals, eigvecs = np.linalg.eig(P)
    order = np.argsort(-np.abs(eigvals), kind="stable")
    trivial = int(np.argmin(np.abs(eigvals - 1.0)))
    columns: list[np.ndarray] = []
    taken: list[complex] = []
    for idx in order:
        if len(taken) >= n_macro - 1:
            break
        if int(idx) == trivial:
            continue
        lam = eigvals[idx]
        # Skip the conjugate twin of an already-taken complex pair.
        if any(np.isclose(lam, t.conjugate()) and abs(lam.imag) > 1e-10 for t in taken):
            continue
        taken.append(lam)
        vec = eigvecs[:, idx]
        columns.append(vec.real)
        if np.abs(vec.imag).max() > 1e-10:
            columns.append(vec.imag)
    embedding = np.column_stack(columns)
    return _best_kmeans(embedding, n_macro, np.random.default_rng(seed), 4)


def chapman_kolmogorov_error(P_tau: np.ndarray, P_2tau: np.ndarray, k: int) -> float:
    """Chapman–Kolmogorov error ``||P_tau^k - P_2tau||_inf``.

    ``P_2tau`` is the kernel estimated directly at lag ``k * tau``
    (the argument name follows the ``k = 2`` doubling used in
    validation); ``k`` is the power. The infinity norm is the matrix
    infinity norm: the maximum absolute row sum of the difference.
    """
    P_tau = np.asarray(P_tau, dtype=float)
    P_2tau = np.asarray(P_2tau, dtype=float)
    if P_tau.shape != P_2tau.shape:
        raise ValueError(
            f"shape mismatch: P_tau shape {P_tau.shape} vs "
            f"P_2tau shape {P_2tau.shape}"
        )
    if k < 1:
        raise ValueError(f"k={k} must be >= 1 (the CK power)")
    P_tau = validate_kernel(P_tau)
    P_2tau = validate_kernel(P_2tau)
    predicted = np.linalg.matrix_power(P_tau, k)
    return float(np.abs(predicted - P_2tau).sum(axis=1).max())


def adjusted_rand_index(a: np.ndarray, b: np.ndarray) -> float:
    """Adjusted Rand index between two labellings of the same items.

    Standard combinatorial formula on the contingency table (expected
    agreement under hypergeometric randomness). Returns 1.0 for
    identical partitions up to permutation; the degenerate case where
    both labellings are a single cluster or all singletons (denominator
    zero, partitions necessarily identical up to permutation) also
    returns 1.0. numpy only.
    """
    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()
    if a.shape != b.shape:
        raise ValueError(
            f"shape mismatch: a shape {a.shape} vs b shape {b.shape}"
        )
    if a.size == 0:
        raise ValueError("adjusted_rand_index needs at least one item")
    _, a_inv = np.unique(a, return_inverse=True)
    _, b_inv = np.unique(b, return_inverse=True)
    contingency = np.zeros((a_inv.max() + 1, b_inv.max() + 1), dtype=int)
    np.add.at(contingency, (a_inv, b_inv), 1)

    def pairs(counts: np.ndarray) -> float:
        counts = counts.astype(float)
        return float((counts * (counts - 1) / 2).sum())

    sum_comb = pairs(contingency)
    comb_a = pairs(contingency.sum(axis=1))
    comb_b = pairs(contingency.sum(axis=0))
    total_pairs = float(a.size * (a.size - 1) / 2)
    if total_pairs == 0:
        return 1.0
    expected = comb_a * comb_b / total_pairs
    denominator = 0.5 * (comb_a + comb_b) - expected
    if denominator == 0:
        return 1.0
    return float((sum_comb - expected) / denominator)
