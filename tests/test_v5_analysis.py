"""Tests for scripts/v5_analysis.py Task 3 helpers (frozen v4 HMM pipeline)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "v5_analysis", ROOT / "scripts" / "v5_analysis.py"
)
v5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v5)


def test_zscore_traces_population_and_zero_variance():
    traces = np.array([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0]])
    z = v5.zscore_traces(traces)
    assert z[0] == pytest.approx(
        (np.array([1.0, 2.0, 3.0]) - 2.0) / np.std([1.0, 2.0, 3.0])
    )
    assert z[1].tolist() == [0.0, 0.0, 0.0]


def test_recording_features_unsmoothed_five_features():
    rng = np.random.default_rng(0)
    record = v5.Recording(
        traces=rng.normal(size=(6, 20)), condition="control", seed=1000
    )
    feat = v5.recording_features(record)
    assert feat["label"] == "control_1000"
    assert feat["n_cells"] == 6
    assert feat["n_frames"] == 20
    assert feat["X"].shape == (20, 5)
    # Features come from per-cell z-scored traces.
    from trace_atlas.collective import frame_features

    expected = frame_features(v5.zscore_traces(record.traces))
    for col, name in enumerate(v5.FEATURE_ORDER):
        assert np.allclose(feat["X"][:, col], expected[name])


def test_recording_features_rejects_bad_shape():
    record = v5.Recording(traces=np.zeros((0, 5)), condition="control", seed=1)
    with pytest.raises(ValueError):
        v5.recording_features(record)


def test_load_recording_features_denominator_40_missing_files(tmp_path):
    recordings, errors = v5.load_recording_features(tmp_path)
    assert recordings == []
    assert len(errors) == 40
    assert errors[0]["label"] == "control_1000"
    assert errors[-1]["label"] == "blocked_2019"
    assert all("FileNotFoundError" in e["error"] for e in errors)


def _write_frozen_roster(tmp_path, omit=None):
    for condition, seed in v5.EXPECTED_RECORDINGS:
        if f"{condition}_{seed}" == omit:
            continue
        np.savez(
            tmp_path / f"{condition}_{seed}.npz",
            traces=np.ones((2, 5)),
            condition=condition,
            seed=seed,
        )


def test_load_corpus_rejects_stray_npz(tmp_path):
    _write_frozen_roster(tmp_path)
    np.savez(
        tmp_path / "control_9999.npz",
        traces=np.ones((2, 5)),
        condition="control",
        seed=9999,
    )
    with pytest.raises(ValueError, match="stray recording"):
        v5.load_corpus(tmp_path)


def test_load_corpus_rejects_missing_expected_file(tmp_path):
    _write_frozen_roster(tmp_path, omit="blocked_2019")
    with pytest.raises(ValueError, match="blocked_2019"):
        v5.load_corpus(tmp_path)


def test_frozen_roster_is_40():
    assert v5.EXPECTED_N_RECORDINGS == 40
    assert v5.N_STATES == 4
    assert v5.G_A_THRESHOLD == 0.80
    assert v5.G_C_THRESHOLD == 0.15


def _fake_res(degenerate=False):
    k = 4
    monitor = {
        "converged": True,
        "n_iter_run": 3,
        "history": [0.0, 1.0, 2.0],
        "initial_loglik": 0.0,
        "final_loglik": 2.0,
    }
    P = np.eye(k) if degenerate else np.full((k, k), 0.25)
    if degenerate:
        P[3] = 0.0
    gc1 = {
        "tau": 1,
        "ck": float("nan") if degenerate else 0.01,
        "degenerate_states": [3] if degenerate else [],
        "P_tau": P,
        "P_2tau": P,
        "counts_tau": np.ones((k, k), dtype=int),
        "counts_2tau": np.ones((k, k), dtype=int),
    }
    recordings = [
        {
            "label": f"{c}_{s}",
            "condition": c,
            "seed": s,
            "n_cells": 144,
            "n_frames": 1000,
            "X": np.zeros((1000, 5)),
            "labels": np.zeros(1000, dtype=int),
        }
        for c, s in v5.EXPECTED_RECORDINGS
    ]
    return {
        "recordings": recordings,
        "errors": [],
        "n_recordings_total": 40,
        "n_recordings_used": 40,
        "pooled_frames": 40000,
        "model": SimpleNamespace(
            means_=np.zeros((k, 5)), transmat_=np.full((k, k), 0.25)
        ),
        "mean": np.zeros(5),
        "sd": np.ones(5),
        "monitor": monitor,
        "monitor_b": monitor,
        "occupancy": np.array([10000, 10000, 10000, 10000]),
        "degenerate_states": [3] if degenerate else [],
        "P_pool": P,
        "counts_pool": np.ones((k, k), dtype=int),
        "stationary": np.full(k, 0.25) if not degenerate else np.full(k, np.nan),
        "gate_a": {
            "ari": 0.9,
            "n_half1": 20000,
            "n_half2": 20000,
            "occupancy_a_half2": np.array([5000] * 4),
            "occupancy_b_half2": np.array([5000] * 4),
        },
        "gate_a_pass": True,
        "gate_c_tau1": gc1,
        "gate_c_tau1_pass": not degenerate,
        "gate_c_tau2": None,
        "gate_c_pass_tau": None if degenerate else 1,
        "gate_c_pass": not degenerate,
    }


def test_render_task3_markdown_labels_and_verdicts():
    md = v5.render_task3_markdown(_fake_res())
    assert "toy-synthetic benchmark" in md
    assert "toy generator, not BETSE/biology" in md
    assert "G-A PASSES" in md
    assert "G-C PASSES" in md
    assert "sticky" in md
    assert "denominator 40" in md


def test_render_task3_markdown_degenerate_is_gate_failure():
    md = v5.render_task3_markdown(_fake_res(degenerate=True))
    assert "recorded gate failure" in md
    assert "undefined" in md

def test_fingerprint_from_labels_occupancy_and_kernel():
    # states: 0,0,1,1,0  -> occ [3/5,2/5,0,0]
    # lag-1 pairs: 0->0,0->1,1->1,1->0 ; absent states keep zero rows
    fp = v5.fingerprint_from_labels(np.array([0, 0, 1, 1, 0]), n_states=4)
    assert np.allclose(fp["occupancy"], [0.6, 0.4, 0.0, 0.0])
    assert np.allclose(fp["kernel"][0], [0.5, 0.5, 0.0, 0.0])
    assert np.allclose(fp["kernel"][1], [0.5, 0.5, 0.0, 0.0])
    assert np.allclose(fp["kernel"][2], [0.0, 0.0, 0.0, 0.0])
    assert fp["counts"].tolist()[0][:2] == [1, 1]


def test_fingerprint_distance_is_l1_occupancy_plus_l1_kernel():
    a = {"occupancy": np.array([1.0, 0.0]), "kernel": np.eye(2)}
    b = {"occupancy": np.array([0.0, 1.0]), "kernel": np.zeros((2, 2))}
    # L1 occ = 2, L1 kernel = 2 (identity entries) -> 4
    assert v5.fingerprint_distance(a, b) == pytest.approx(4.0)
    assert v5.fingerprint_distance(a, a) == 0.0


def _fp(occ0):
    occ = np.array([occ0, 1.0 - occ0])
    return {"occupancy": occ, "kernel": np.array([[occ0, 1 - occ0], [1 - occ0, occ0]])}


def test_loro_centroids_exclude_held_out_recording():
    # Leakage-sensitive: perturbing the held-out fingerprint must not
    # change the centroids used to predict it (training folds only).
    fps = [_fp(0.9), _fp(0.8), _fp(0.1), _fp(0.2)]
    conds = ["control", "control", "blocked", "blocked"]
    held = 0
    before = v5.loro_centroids(fps, conds)[held]
    fps2 = list(fps)
    fps2[held] = _fp(0.0)  # extreme perturbation of held-out point
    after = v5.loro_centroids(fps2, conds)[held]
    for cond in conds:
        assert np.allclose(before[cond]["occupancy"], after[cond]["occupancy"])
        assert np.allclose(before[cond]["kernel"], after[cond]["kernel"])
    # held-out point of class control is the only control training member
    # left out manipulated; its own fold control centroid is _fp(0.8)
    assert np.allclose(before["control"]["occupancy"], _fp(0.8)["occupancy"])


def test_loro_nearest_centroid_recovers_separable_conditions():
    fps = [_fp(0.9), _fp(0.8), _fp(0.85), _fp(0.1), _fp(0.2), _fp(0.15)]
    conds = ["control"] * 3 + ["blocked"] * 3
    preds = v5.loro_nearest_centroid_predictions(fps, conds)
    assert preds == conds


def test_gate_b_thresholds_frozen():
    assert v5.G_B_ACCURACY_THRESHOLD == 0.90
    assert v5.G_B_DISTANCE_RATIO == 2.0


def test_render_task4_labels_armv_and_exploratory():
    gb = {
        "accuracy": 0.95, "n_correct": 38, "n_total": 40,
        "n_recordings_used": 40, "n_errors": 0, "errors": [],
        "median_cross": 1.2, "median_within": 0.3, "ratio": 4.0,
        "n_cross_pairs": 400, "n_within": 40, "pass": True,
        "predictions": [],
    }
    expl = {
        "accuracy": 0.5, "median_cross": 0.4, "median_within": 0.3,
        "ratio": 0.4 / 0.3, "pass": False, "n_correct": 20, "n_total": 40,
        "n_cross_pairs": 400, "n_within": 40,
    }
    md = v5.render_task4_markdown(gb, expl)
    assert "toy-synthetic" in md
    assert "skipped-by-audit" in md
    assert "exploratory" in md.lower()
    assert "cannot overturn" in md
    assert "G-B PASSES" in md
