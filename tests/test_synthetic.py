"""Tests for the toy FitzHugh-Nagumo synthetic corpus (v5 Arm S fallback).

Frozen plan values (docs/superpowers/plans/2026-12-21-v5-condition-contrast.md):
grid 12x12, dt=0.1, 4000 steps, record every 4 -> 1000 frames x 144 cells;
control D=0.15 (seeds 1000-1019), blocked D=0.015 (seeds 2000-2019).
Small-step keyword overrides keep most tests cheap.
"""

import inspect

import numpy as np
import pytest

from trace_atlas.synthetic import (
    BLOCKED_D,
    BLOCKED_SEEDS,
    CONTROL_D,
    CONTROL_SEEDS,
    Recording,
    condition_contrast,
    generate_toy_corpus,
    generate_toy_recording,
    mean_pairwise_corr,
)

SMALL = dict(grid=4, steps=40, record_every=4)


def test_frozen_defaults_match_plan():
    sig = inspect.signature(generate_toy_recording)
    assert sig.parameters["grid"].default == 12
    assert sig.parameters["steps"].default == 4000
    assert sig.parameters["dt"].default == 0.1
    assert sig.parameters["record_every"].default == 4
    assert CONTROL_D == 0.15
    assert BLOCKED_D == 0.015
    assert CONTROL_SEEDS == tuple(range(1000, 1020))
    assert BLOCKED_SEEDS == tuple(range(2000, 2020))
    csig = inspect.signature(generate_toy_corpus)
    assert csig.parameters["n_per_condition"].default == 20


def test_determinism_same_seed_identical():
    a = generate_toy_recording(1000, "control", **SMALL)
    b = generate_toy_recording(1000, "control", **SMALL)
    np.testing.assert_array_equal(a.traces, b.traces)
    assert a.condition == b.condition == "control"
    assert a.seed == 1000


def test_different_seed_differs():
    a = generate_toy_recording(1000, "control", **SMALL)
    b = generate_toy_recording(1001, "control", **SMALL)
    assert not np.array_equal(a.traces, b.traces)


def test_condition_changes_traces_same_seed():
    a = generate_toy_recording(1000, "control", **SMALL)
    b = generate_toy_recording(1000, "blocked", **SMALL)
    assert not np.array_equal(a.traces, b.traces)
    assert b.condition == "blocked"


def test_small_shape_and_finite():
    rec = generate_toy_recording(7, "control", **SMALL)
    assert rec.traces.shape == (16, 10)  # grid^2 cells x steps/record_every frames
    assert np.all(np.isfinite(rec.traces))


def test_production_default_shape():
    rec = generate_toy_recording(1000, "control")
    assert rec.traces.shape == (144, 1000)
    assert np.all(np.isfinite(rec.traces))


def test_corpus_labels_seeds_mapping():
    corpus = generate_toy_corpus(n_per_condition=2, **SMALL)
    assert [(r.condition, r.seed) for r in corpus] == [
        ("control", 1000),
        ("control", 1001),
        ("blocked", 2000),
        ("blocked", 2001),
    ]
    assert all(r.traces.shape == (16, 10) for r in corpus)


def test_invalid_condition_rejected():
    with pytest.raises(ValueError):
        generate_toy_recording(0, "bogus", **SMALL)


def test_mean_pairwise_corr_identical_rows_is_one():
    row = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    rec = Recording(traces=np.vstack([row, row, row]), condition="control", seed=0)
    assert mean_pairwise_corr(rec) == pytest.approx(1.0)


def test_condition_contrast_known_value():
    t = np.arange(50, dtype=float)
    sync = np.vstack([t, t, t])  # pairwise corr exactly 1
    indep = np.vstack([t, t[::-1].copy(), np.sin(t)])  # mixed corr
    records = [
        Recording(traces=sync, condition="control", seed=1000),
        Recording(traces=indep, condition="blocked", seed=2000),
    ]
    expected = abs(1.0 - mean_pairwise_corr(records[1]))
    assert condition_contrast(records) == pytest.approx(expected)
    assert condition_contrast(records) > 0.5
