"""Wake trimming, contiguous-block ids, stability classification."""

import numpy as np

from sleepcnn.cleaning import (assign_block_ids, classify_stability,
                               wake_trim_indices)
from sleepcnn.constants import (LABEL_NONE, STABILITY_INDETERMINATE,
                                STABILITY_STABLE, STABILITY_TRANSITION)


def test_wake_trim_margin_and_internal_wake_preserved():
    # labels: 100 W | 200 sleep | 100 W   (margin 60 epochs = 30 min)
    labels = np.array([0] * 100 + [2] * 200 + [0] * 100, dtype=np.int8)
    tr = wake_trim_indices(labels, margin_epochs=60, enabled=True)
    assert (tr.first_orig_idx, tr.last_orig_idx) == (40, 359)
    kept = labels[tr.first_orig_idx: tr.last_orig_idx + 1]
    assert (kept == 0).sum() == 120  # internal wake epochs stay


def test_wake_trim_clips_to_recording_bounds():
    labels = np.array([0] * 10 + [1] * 5 + [0] * 10, dtype=np.int8)
    tr = wake_trim_indices(labels, margin_epochs=60, enabled=True)
    assert (tr.first_orig_idx, tr.last_orig_idx) == (0, 24)


def test_no_sleep_flagged_not_invented():
    labels = np.zeros(50, dtype=np.int8)  # all wake
    tr = wake_trim_indices(labels, margin_epochs=60, enabled=True)
    assert not tr.applied and tr.note == "no_valid_sleep_epochs"


def test_trim_disabled_keeps_everything():
    labels = np.array([0] * 50 + [2] * 10, dtype=np.int8)
    tr = wake_trim_indices(labels, margin_epochs=60, enabled=False)
    assert tr.note == "disabled"
    assert (tr.first_orig_idx, tr.last_orig_idx) == (0, 59)


def test_block_ids_split_on_gaps():
    orig = np.array([0, 1, 2, 5, 6, 9])
    assert assign_block_ids(orig).tolist() == [0, 0, 0, 1, 1, 2]


def test_stability_uses_original_adjacency_not_positions():
    # epochs 0,1,2 W | gap (3 excluded) | 4,5 N2 | 6 W
    orig = np.array([0, 1, 2, 4, 5, 6])
    labs = np.array([0, 0, 0, 2, 2, 0])
    s = classify_stability(orig, labs)
    exp = [STABILITY_INDETERMINATE,   # 0: no prev
           STABILITY_STABLE,         # 1: W-W-W
           STABILITY_INDETERMINATE,  # 2: next orig idx 3 missing
           STABILITY_INDETERMINATE,  # 4: prev orig idx 3 missing -> no gap-jump
           STABILITY_TRANSITION,     # 5: next orig idx 6 is W != N2
           STABILITY_TRANSITION]     # 6: prev orig idx 5 is N2 != W
    assert s.tolist() == exp


def test_stability_never_compares_across_recording_edge():
    orig = np.array([7, 8])
    labs = np.array([3, 3])
    s = classify_stability(orig, labs)
    assert s.tolist() == [STABILITY_INDETERMINATE, STABILITY_INDETERMINATE]
