"""Tests for the frozen diagonal-Gaussian HMM wrapper and G0 recovery."""

from itertools import permutations

import numpy as np
import pytest

from trace_atlas.hmm_states import HMM_CONFIG, decode_hmm, train_hmm
from trace_atlas.microstates import adjusted_rand_index


# --- G0 synthetic generator (test-local; known 4-state diag-Gaussian HMM) ---

TRUE_MEANS = np.array(
    [
        [2.0, 2.0, 0.0, 0.0, 0.0],
        [-2.0, 2.0, 0.0, 0.0, 0.0],
        [0.0, -2.0, 2.0, 0.0, 0.0],
        [0.0, -2.0, -2.0, 2.0, 2.0],
    ]
)
# Per-state diagonal emission variances (frames x 5 features).
TRUE_VARS = np.array(
    [
        [0.30, 0.40, 0.50, 0.40, 0.30],
        [0.40, 0.30, 0.40, 0.50, 0.40],
        [0.50, 0.40, 0.30, 0.40, 0.30],
        [0.40, 0.50, 0.40, 0.30, 0.50],
    ]
)
TRUE_TRANSITIONS = np.array(
    [
        [0.88, 0.06, 0.03, 0.03],
        [0.03, 0.88, 0.06, 0.03],
        [0.03, 0.03, 0.88, 0.06],
        [0.06, 0.03, 0.03, 0.88],
    ]
)
TRUE_START = np.array([0.25, 0.25, 0.25, 0.25])


def _simulate_g0(n_sequences=28, n_frames=250, seed=20261221):
    """Seeded known-HMM generator: 28 sequences x 250 frames, 5 features."""
    rng = np.random.default_rng(seed)
    sequences, truths = [], []
    for _ in range(n_sequences):
        states = np.empty(n_frames, dtype=int)
        states[0] = rng.choice(4, p=TRUE_START)
        uniforms = rng.random(n_frames)
        for t in range(1, n_frames):
            states[t] = int(
                np.searchsorted(
                    np.cumsum(TRUE_TRANSITIONS[states[t - 1]]), uniforms[t]
                )
            )
        emissions = TRUE_MEANS[states] + rng.normal(
            size=(n_frames, TRUE_MEANS.shape[1])
        ) * np.sqrt(TRUE_VARS[states])
        sequences.append(emissions)
        truths.append(states)
    return sequences, truths


def _best_alignment(true_all, decoded_all):
    """Permutation (est label -> true label) maximising agreement, by brute force."""
    best_perm, best_agree = None, -1
    for perm in permutations(range(4)):
        # perm[true_label] = estimated label
        mapped = np.array([perm[s] for s in true_all])
        agree = int((mapped == decoded_all).sum())
        if agree > best_agree:
            best_perm, best_agree = perm, agree
    return best_perm


# --- frozen config ----------------------------------------------------------


def test_hmm_config_is_exactly_the_frozen_config():
    assert HMM_CONFIG == {
        "n_components": 4,
        "covariance_type": "diag",
        "n_iter": 200,
        "tol": 1e-4,
        "random_state": 0,
        "init_params": "stmc",
        "min_covar": 1e-3,
    }


# --- train_hmm / decode_hmm interface --------------------------------------


def _tiny_sequences(seed=7):
    rng = np.random.default_rng(seed)
    centres = np.array([[3.0, 0.0], [-3.0, 0.0], [0.0, 3.0], [0.0, -3.0]])
    seqs = []
    for s in range(3):
        labels = rng.integers(0, 4, size=120)
        seqs.append(centres[labels] + rng.normal(scale=0.3, size=(120, 2)))
    return seqs


def test_train_hmm_returns_model_with_frozen_config_attributes():
    model, mean, sd = train_hmm(_tiny_sequences())
    assert model.n_components == 4
    assert model.covariance_type == "diag"
    assert model.n_iter == 200
    assert model.tol == 1e-4
    assert model.random_state == 0
    assert model.init_params == "stmc"
    assert model.min_covar == pytest.approx(1e-3)
    assert model.transmat_.shape == (4, 4)
    assert mean.shape == (2,)
    assert sd.shape == (2,)


def test_train_hmm_pooled_standardisation_matches_pooled_moments():
    seqs = _tiny_sequences()
    _, mean, sd = train_hmm(seqs)
    pooled = np.concatenate(seqs, axis=0)
    np.testing.assert_allclose(mean, pooled.mean(axis=0))
    np.testing.assert_allclose(sd, pooled.std(axis=0))  # population std


def test_decode_constant_sequence_returns_single_repeated_label():
    # Training sequences all start at the first centre, so the fitted
    # start distribution and the emission for that centre agree.
    rng = np.random.default_rng(11)
    centres = np.array([[3.0, 0.0], [-3.0, 0.0], [0.0, 3.0], [0.0, -3.0]])
    seqs = [
        np.concatenate(
            [c + rng.normal(scale=0.3, size=(30, 2)) for c in centres]
        )
        for _ in range(4)
    ]
    model, mean, sd = train_hmm(seqs)
    constant = np.tile(np.array([[3.0, 0.0]]), (30, 1))
    labels = decode_hmm(model, mean, sd, constant)
    assert labels.shape == (30,)
    assert len(np.unique(labels)) == 1


# --- G0 synthetic recovery gate --------------------------------------------


def test_g0_synthetic_recovery_ari_and_aligned_transition_l1():
    sequences, truths = _simulate_g0()
    model, mean, sd = train_hmm(sequences)

    decoded = [decode_hmm(model, mean, sd, X) for X in sequences]
    true_all = np.concatenate(truths)
    decoded_all = np.concatenate(decoded)

    ari = adjusted_rand_index(decoded_all, true_all)
    assert ari >= 0.80

    # Align estimated labels to true labels by best agreement (permutation).
    perm = _best_alignment(true_all, decoded_all)  # perm[true] = estimated
    aligned = np.empty_like(model.transmat_)
    for true_i in range(4):
        for true_j in range(4):
            aligned[true_i, true_j] = model.transmat_[perm[true_i], perm[true_j]]
    transition_l1 = float(np.abs(aligned - TRUE_TRANSITIONS).sum())
    assert transition_l1 <= 0.20
