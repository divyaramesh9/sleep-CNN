"""Wake trimming, contiguous-block ids, stability classification."""

import numpy as np


def test_wake_trim_margin_and_internal_wake_preserved(nb):
    labels = np.array([0] * 100 + [2] * 200 + [0] * 100, dtype=np.int8)
    tr = nb["wake_trim_indices"](labels, margin_epochs=60, enabled=True)
    assert (tr["first"], tr["last"]) == (40, 359)
    kept = labels[tr["first"]: tr["last"] + 1]
    assert (kept == 0).sum() == 120  # internal wake epochs stay


def test_wake_trim_clips_to_recording_bounds(nb):
    labels = np.array([0] * 10 + [1] * 5 + [0] * 10, dtype=np.int8)
    tr = nb["wake_trim_indices"](labels, margin_epochs=60, enabled=True)
    assert (tr["first"], tr["last"]) == (0, 24)


def test_no_sleep_flagged_not_invented(nb):
    tr = nb["wake_trim_indices"](np.zeros(50, dtype=np.int8),
                                 margin_epochs=60, enabled=True)
    assert not tr["applied"] and tr["note"] == "no_valid_sleep_epochs"


def test_trim_disabled_keeps_everything(nb):
    tr = nb["wake_trim_indices"](np.array([0] * 50 + [2] * 10, np.int8),
                                 margin_epochs=60, enabled=False)
    assert tr["note"] == "disabled"
    assert (tr["first"], tr["last"]) == (0, 59)


def test_block_ids_split_on_gaps(nb):
    orig = np.array([0, 1, 2, 5, 6, 9])
    assert nb["assign_block_ids"](orig).tolist() == [0, 0, 0, 1, 1, 2]


def test_stability_uses_original_adjacency_not_positions(nb):
    # epochs 0,1,2 W | gap (3 excluded) | 4,5 N2 | 6 W
    orig = np.array([0, 1, 2, 4, 5, 6])
    labs = np.array([0, 0, 0, 2, 2, 0])
    s = nb["classify_stability"](orig, labs)
    assert s.tolist() == [2, 0, 2, 2, 1, 1]  # see docstring cases


def test_stability_never_compares_across_recording_edge(nb):
    s = nb["classify_stability"](np.array([7, 8]), np.array([3, 3]))
    assert s.tolist() == [2, 2]
