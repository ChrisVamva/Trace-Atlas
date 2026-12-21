"""Diagonal-Gaussian HMM over pooled-standardised per-frame features.

Frozen configuration (pre-registered v4 plan, Task 0): do not tune.
Training pools every sequence for standardisation and for the shared
EM fit (sequences concatenated with their lengths); decoding is
Viterbi per sequence under the stored pooled mean/sd.
"""

from __future__ import annotations

import numpy as np
from hmmlearn.hmm import GaussianHMM

__all__ = ["HMM_CONFIG", "decode_hmm", "train_hmm"]

HMM_CONFIG: dict = {
    "n_components": 4,
    "covariance_type": "diag",
    "n_iter": 200,
    "tol": 1e-4,
    "random_state": 0,
    "init_params": "stmc",
    "min_covar": 1e-3,
}


def _standardise_with(X: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Column z-score under stored moments; zero-variance columns -> zeros."""
    out = np.zeros_like(X, dtype=float)
    np.divide(X - mean, sd, out=out, where=sd > 0)
    return out


def train_hmm(sequences: list[np.ndarray]) -> tuple[GaussianHMM, np.ndarray, np.ndarray]:
    """Fit the frozen HMM on pooled-standardised sequences.

    Standardisation moments (population mean/std) are computed over all
    frames of all sequences pooled. Returns ``(model, mean, sd)``.
    """
    sequences = [np.asarray(X, dtype=float) for X in sequences]
    pooled = np.concatenate(sequences, axis=0)
    mean = pooled.mean(axis=0)
    sd = pooled.std(axis=0)
    lengths = [X.shape[0] for X in sequences]
    X = np.concatenate(
        [_standardise_with(seq, mean, sd) for seq in sequences], axis=0
    )
    model = GaussianHMM(**HMM_CONFIG)
    model.fit(X, lengths)
    return model, mean, sd


def decode_hmm(
    model: GaussianHMM, mean: np.ndarray, sd: np.ndarray, X: np.ndarray
) -> np.ndarray:
    """Viterbi-decode one raw (unstandardised) sequence."""
    X = _standardise_with(np.asarray(X, dtype=float), mean, sd)
    return model.predict(X)  # hmmlearn predict = Viterbi (most likely states)
