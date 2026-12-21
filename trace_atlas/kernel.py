"""Finite Markov kernels and Schur-complement traces.

Implements the trace-chain formula of Hoffman, Prakash & Chattopadhyay
(2025), "Traces of Consciousness", eq. 12: for a kernel ``P`` partitioned
by a visible subset ``A`` (and hidden complement ``A'``) into blocks
``a`` (A->A), ``b`` (A->A'), ``c`` (A'->A'), ``d`` (A'->A), the trace on
``A`` is ``p_A = a + b (I - c)^{-1} d`` — the distribution of the next
visible state after any number of hidden excursions.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

ROW_SUM_TOL = 1e-6


def validate_kernel(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("kernel must be a square 2D matrix")
    if not np.isfinite(P).all():
        raise ValueError("kernel entries must be finite")
    if (P < 0).any():
        raise ValueError("kernel entries must be non-negative")
    if not np.allclose(P.sum(axis=1), 1.0, atol=ROW_SUM_TOL):
        raise ValueError("kernel rows must sum to 1")
    return P


def _check_visible(visible: Sequence[int], n: int) -> list[int]:
    visible = list(visible)
    if not visible:
        raise ValueError("visible subset must be non-empty")
    if len(set(visible)) != len(visible):
        raise ValueError("visible subset must not contain duplicates")
    out_of_range = any(
        not isinstance(v, (int, np.integer)) or v < 0 or v >= n
        for v in visible
    )
    if out_of_range:
        raise ValueError("visible indices out of range")
    return [int(v) for v in visible]


def schur_trace(P: np.ndarray, visible: Sequence[int]) -> np.ndarray:
    """Trace of kernel ``P`` on the visible subset, in the given order."""
    P = validate_kernel(P)
    n = P.shape[0]
    vis = _check_visible(visible, n)
    if len(vis) == n:
        return P[np.ix_(vis, vis)].copy()
    hid = [i for i in range(n) if i not in set(vis)]
    a = P[np.ix_(vis, vis)]
    b = P[np.ix_(vis, hid)]
    c = P[np.ix_(hid, hid)]
    d = P[np.ix_(hid, vis)]
    try:
        # Solve (I - c) X = d  ==  (sum_{k>=0} c^k) d, the excursion sum.
        excursion = np.linalg.solve(np.eye(len(hid)) - c, d)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "hidden block (I - c) is singular; chain may never return "
            "to the visible subset"
        ) from exc
    return a + b @ excursion


def sampled_trace(
    run: Sequence[int], visible: Sequence[int], n_states: int
) -> tuple[np.ndarray, np.ndarray]:
    """Empirical trace: delete hidden states from ``run``, count transitions.

    Returns ``(probs, counts)``. Rows with no observed outgoing transition
    are NaN in ``probs`` (finite-sample artefact per the paper, §3),
    not zeros.
    """
    vis = _check_visible(visible, n_states)
    index = {state: i for i, state in enumerate(vis)}
    sub = [index[s] for s in run if s in index]
    counts = np.zeros((len(vis), len(vis)), dtype=int)
    for src, dst in zip(sub, sub[1:]):
        counts[src, dst] += 1
    totals = counts.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        probs = counts / totals
    return probs, counts


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    """Stationary distribution ``mu`` with ``mu @ P == mu`` and sum 1."""
    P = validate_kernel(P)
    n = P.shape[0]
    # Solve (P^T - I) mu = 0 with the last equation replaced by sum(mu)=1.
    system = (P.T - np.eye(n))
    system[-1, :] = 1.0
    rhs = np.zeros(n)
    rhs[-1] = 1.0
    try:
        mu = np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError as exc:
        raise ValueError("no unique stationary distribution "
                         "(chain is not ergodic)") from exc
    if (mu < -1e-9).any() or not np.isfinite(mu).all():
        raise ValueError("no unique stationary distribution "
                         "(chain is not ergodic)")
    mu = np.clip(mu, 0.0, None)
    return mu / mu.sum()
