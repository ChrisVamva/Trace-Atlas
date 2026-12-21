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

from trace_atlas.collective import frame_features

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
