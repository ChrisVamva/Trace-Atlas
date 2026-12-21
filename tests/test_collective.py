"""Tests for collective per-frame features.

Expected values are hand-computed from the 3x4 matrix below (rows are
cells, columns are frames):

    frame 0: [1, 2, 3]   frame 1: [0, 0, 0]   (all-zero frame)
    frame 2: [-1, 0, 1]  frame 3: [2, 2, 2]

- mean_signal:          mean over cells
- active_fraction:      fraction of cells with z > 1 (strictly)
- rss:                  sqrt(sum(z^2)) over cells
- participation_ratio:  (sum z^2)^2 / (n_cells * sum z^4), 0.0 if sum z^2 == 0
- std_signal:           population std over cells (ddof=0)
"""

import numpy as np
import pytest

from trace_atlas.collective import frame_features, smoothed_features

TRACES = np.array(
    [
        [1.0, 0.0, -1.0, 2.0],
        [2.0, 0.0, 0.0, 2.0],
        [3.0, 0.0, 1.0, 2.0],
    ]
)

EXPECTED_KEYS = [
    "mean_signal",
    "active_fraction",
    "rss",
    "participation_ratio",
    "std_signal",
]


def test_frame_features_keys_exact_and_in_definition_order():
    feats = frame_features(TRACES)
    assert list(feats.keys()) == EXPECTED_KEYS


def test_frame_features_one_value_per_frame():
    feats = frame_features(TRACES)
    for key in EXPECTED_KEYS:
        assert isinstance(feats[key], np.ndarray)
        assert feats[key].shape == (4,)


def test_mean_signal_hand_checked():
    # frame 0: (1+2+3)/3 = 2; frame 1: 0; frame 2: 0; frame 3: 2
    np.testing.assert_allclose(
        frame_features(TRACES)["mean_signal"], [2.0, 0.0, 0.0, 2.0]
    )


def test_active_fraction_hand_checked():
    # z > 1 strictly: frame 0: 2 of 3 (z=1 excluded); frame 1: 0;
    # frame 2: 0 (z=1 excluded); frame 3: 3 of 3
    np.testing.assert_allclose(
        frame_features(TRACES)["active_fraction"], [2 / 3, 0.0, 0.0, 1.0]
    )


def test_rss_hand_checked():
    # frame 0: sqrt(1+4+9)=sqrt(14); frame 1: 0; frame 2: sqrt(2); frame 3: sqrt(12)
    np.testing.assert_allclose(
        frame_features(TRACES)["rss"],
        [np.sqrt(14), 0.0, np.sqrt(2), np.sqrt(12)],
    )


def test_participation_ratio_hand_checked():
    # frame 0: 14^2 / (3*(1+16+81)) = 196/294 = 2/3
    # frame 1: zero frame -> guarded 0.0
    # frame 2: 2^2 / (3*(1+0+1)) = 4/6 = 2/3
    # frame 3: 12^2 / (3*48) = 1 (all cells equal)
    np.testing.assert_allclose(
        frame_features(TRACES)["participation_ratio"],
        [2 / 3, 0.0, 2 / 3, 1.0],
    )


def test_std_signal_hand_checked():
    # frame 0: mean 2, var (1+0+1)/3 = 2/3; frame 1: 0
    # frame 2: mean 0, var 2/3; frame 3: all equal -> 0
    np.testing.assert_allclose(
        frame_features(TRACES)["std_signal"],
        [np.sqrt(2 / 3), 0.0, np.sqrt(2 / 3), 0.0],
    )


def test_zero_frame_participation_ratio_is_zero_and_no_nan_anywhere():
    feats = frame_features(TRACES)
    assert feats["participation_ratio"][1] == 0.0
    for key in EXPECTED_KEYS:
        assert not np.isnan(feats[key]).any(), key


# --- smoothed_features ------------------------------------------------------
# 2 identical cells with trace values 0..6 per frame, so mean_signal is
# exactly 0,1,2,3,4,5,6. Centred window=5 rolling mean, edge-shrunk (the
# window is clipped at the boundary, mean over the frames available):
#   i=0: mean(0,1,2)   = 1.0     i=4: mean(2,3,4,5,6) = 4.0
#   i=1: mean(0,1,2,3) = 1.5     i=5: mean(3,4,5,6)   = 4.5
#   i=2: mean(0..4)    = 2.0     i=6: mean(4,5,6)     = 5.0
#   i=3: mean(1..5)    = 3.0
SMOOTH_TRACES = np.array([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]] * 2)


def test_smoothed_features_hand_checked_window5():
    feats = smoothed_features(SMOOTH_TRACES, window=5)
    assert list(feats.keys()) == EXPECTED_KEYS
    np.testing.assert_allclose(
        feats["mean_signal"], [1.0, 1.5, 2.0, 3.0, 4.0, 4.5, 5.0]
    )
    # Constant zero feature stays zero; active_fraction (0,0,1,1,1,1,1)
    # smoothed at edges: i=0 mean(0,0,1)=1/3, i=6 mean(1,1,1)=1.
    np.testing.assert_allclose(feats["std_signal"], np.zeros(7))
    np.testing.assert_allclose(feats["active_fraction"][0], 1 / 3)
    np.testing.assert_allclose(feats["active_fraction"][-1], 1.0)
    for key in EXPECTED_KEYS:
        assert feats[key].shape == (7,)


def test_smoothed_features_window1_is_identity():
    raw = frame_features(SMOOTH_TRACES)
    got = smoothed_features(SMOOTH_TRACES, window=1)
    for key in EXPECTED_KEYS:
        np.testing.assert_allclose(got[key], raw[key])


def test_smoothed_features_default_window_is_5():
    np.testing.assert_allclose(
        smoothed_features(SMOOTH_TRACES)["mean_signal"],
        smoothed_features(SMOOTH_TRACES, window=5)["mean_signal"],
    )


@pytest.mark.parametrize("window", [0, 2, 4, -3, 2.5, True])
def test_smoothed_features_rejects_non_odd_positive_int_window(window):
    with pytest.raises(ValueError, match="window"):
        smoothed_features(SMOOTH_TRACES, window=window)
