"""Annotation expansion, offset alignment, coverage/exclusion policy."""

import numpy as np

from sleepcnn.annotations import label_epochs
from sleepcnn.constants import LABEL_NONE


def lab(annotations, offset=0.0, n_epochs=10, dur_s=300.0):
    on = np.array([a[0] for a in annotations])
    du = np.array([a[1] for a in annotations])
    de = [a[2] for a in annotations]
    return label_epochs(on, du, de, offset, n_epochs, 30, dur_s)


def test_multi_epoch_annotation_expands():
    # one 150 s entry == five 30 s epochs, never 1 entry == 1 epoch
    el = lab([(0, 150, "Sleep stage 2")], n_epochs=5)
    assert el.labels.tolist() == [2, 2, 2, 2, 2]


def test_five_stage_mapping():
    el = lab([(0, 30, "Sleep stage W"), (30, 30, "Sleep stage 1"),
              (60, 30, "Sleep stage 2"), (90, 30, "Sleep stage 3"),
              (120, 30, "Sleep stage 4"), (150, 30, "Sleep stage R")],
             n_epochs=6, dur_s=180.0)
    # stage 4 merged into N3 (3)
    assert el.labels.tolist() == [0, 1, 2, 3, 3, 4]


def test_annotation_offset_shifts_labels():
    # hypnogram file started 60 s AFTER the PSG: onset 0 means PSG t=60 s
    el = lab([(0, 30, "Sleep stage 1")], offset=60.0, n_epochs=4,
             dur_s=120.0)
    assert el.labels.tolist() == [LABEL_NONE, LABEL_NONE, 1, LABEL_NONE]
    assert el.reasons[0] == "uncovered"
    assert el.reasons[3] == "uncovered"


def test_partial_coverage_excluded_not_relabeled():
    # annotation covers only half of epoch 1 -> partial -> excluded
    el = lab([(0, 45, "Sleep stage 2")], n_epochs=2, dur_s=60.0)
    assert el.labels.tolist() == [2, LABEL_NONE]
    assert el.reasons[1] == "partial_coverage"


def test_conflicting_overlap_excluded():
    # two different stages overlap epoch 0 -> ambiguous -> excluded,
    # while the following fully-covered epoch still gets its label.
    el = lab([(0, 30, "Sleep stage 2"), (15, 60, "Sleep stage 3")],
             n_epochs=3, dur_s=90.0)
    assert el.labels.tolist() == [LABEL_NONE, 3, LABEL_NONE]
    assert el.reasons[0] == "conflicting_annotations"
    assert el.reasons[2] == "partial_coverage"


def test_movement_and_unscored_excluded_with_reason():
    el = lab([(0, 30, "Movement time"), (30, 30, "Sleep stage ?"),
              (60, 30, "Sleep stage R")], n_epochs=3, dur_s=90.0)
    assert el.labels.tolist() == [LABEL_NONE, LABEL_NONE, 4]
    assert el.reasons[:2] == ["movement", "unscored"]


def test_uncovered_epochs_never_silently_labelled():
    el = lab([(300, 30, "Sleep stage 1")], n_epochs=20, dur_s=600.0)
    assert (el.labels == LABEL_NONE).sum() == 19
    assert el.labels[10] == 1


def test_non_epoch_aligned_and_out_of_bounds_reported():
    el = lab([(0, 17, "Sleep stage 2"),   # 17 s: not multiple of 30
              (700, 60, "Sleep stage 2")],  # starts beyond signal
             n_epochs=10, dur_s=300.0)
    texts = " ".join(el.annotation_issues)
    assert "non-epoch-aligned" in texts
    assert "outside signal bounds" in texts
