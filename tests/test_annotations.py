"""Annotation expansion, offset alignment, coverage/exclusion policy.

Exercises the notebook's label_epochs helper.
"""

import numpy as np


def lab(nb, annotations, offset=0.0, n_epochs=10, dur_s=300.0):
    return nb["label_epochs"](
        np.array([a[0] for a in annotations]),
        np.array([a[1] for a in annotations]),
        [a[2] for a in annotations],
        offset, n_epochs, 30, dur_s)


def test_multi_epoch_annotation_expands(nb):
    # one 150 s entry == five 30 s epochs, never 1 entry == 1 epoch
    el = lab(nb, [(0, 150, "Sleep stage 2")], n_epochs=5)
    assert el["labels"].tolist() == [2, 2, 2, 2, 2]


def test_five_stage_mapping(nb):
    el = lab(nb, [(0, 30, "Sleep stage W"), (30, 30, "Sleep stage 1"),
                  (60, 30, "Sleep stage 2"), (90, 30, "Sleep stage 3"),
                  (120, 30, "Sleep stage 4"), (150, 30, "Sleep stage R")],
             n_epochs=6, dur_s=180.0)
    assert el["labels"].tolist() == [0, 1, 2, 3, 3, 4]  # 4 merged into N3


def test_annotation_offset_shifts_labels(nb):
    # hypnogram file started 60 s AFTER the PSG: onset 0 means PSG t=60 s
    el = lab(nb, [(0, 30, "Sleep stage 1")], offset=60.0, n_epochs=4,
             dur_s=120.0)
    assert el["labels"].tolist() == [-1, -1, 1, -1]
    assert el["reasons"][0] == "uncovered"
    assert el["reasons"][3] == "uncovered"


def test_partial_coverage_excluded_not_relabeled(nb):
    el = lab(nb, [(0, 45, "Sleep stage 2")], n_epochs=2, dur_s=60.0)
    assert el["labels"].tolist() == [2, -1]
    assert el["reasons"][1] == "partial_coverage"


def test_conflicting_overlap_excluded(nb):
    # epoch 0 has two different stages -> ambiguous -> excluded
    el = lab(nb, [(0, 30, "Sleep stage 2"), (15, 60, "Sleep stage 3")],
             n_epochs=3, dur_s=90.0)
    assert el["labels"].tolist() == [-1, 3, -1]
    assert el["reasons"][0] == "conflicting_annotations"
    assert el["reasons"][2] == "partial_coverage"


def test_movement_and_unscored_excluded_with_reason(nb):
    el = lab(nb, [(0, 30, "Movement time"), (30, 30, "Sleep stage ?"),
                  (60, 30, "Sleep stage R")], n_epochs=3, dur_s=90.0)
    assert el["labels"].tolist() == [-1, -1, 4]
    assert el["reasons"][:2] == ["movement", "unscored"]


def test_uncovered_epochs_never_silently_labelled(nb):
    el = lab(nb, [(300, 30, "Sleep stage 1")], n_epochs=20, dur_s=600.0)
    assert (el["labels"] == -1).sum() == 19
    assert el["labels"][10] == 1


def test_non_epoch_aligned_and_out_of_bounds_reported(nb):
    el = lab(nb, [(0, 17, "Sleep stage 2"),
                  (700, 60, "Sleep stage 2")], n_epochs=10, dur_s=300.0)
    texts = " ".join(el["annotation_issues"])
    assert "non-epoch-aligned" in texts
    assert "outside signal bounds" in texts
