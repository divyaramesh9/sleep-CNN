"""Fixed subject-grouped 80/10/10 split."""

import numpy as np

from sleepcnn.split import (allocation_counts, assign_subjects,
                            build_manifest, check_disjoint)


class DummyCfg:
    split_seed = 42
    split_fractions = {"train": 0.8, "validation": 0.1, "test": 0.1}


def fake_inventory(subjects, nights=(1, 2)):
    recs = {}
    for s in subjects:
        for n in nights:
            rid = f"SC4{s:02d}{n}"
            recs[rid] = {"recording_id": rid, "subject_id": s, "night": n}
    return {"subjects": sorted(subjects), "recordings": recs}


def test_counts_78():
    assert allocation_counts(78, DummyCfg.split_fractions) == \
        {"train": 62, "validation": 8, "test": 8}


def test_counts_other_inventory_rounding_rule():
    c = allocation_counts(10, DummyCfg.split_fractions)
    assert c == {"train": 8, "validation": 1, "test": 1}
    assert sum(c.values()) == 10


def test_deterministic_and_disjoint():
    subs = list(range(78))
    a = assign_subjects(subs, 42, allocation_counts(78, {}))
    b = assign_subjects(subs, 42, allocation_counts(78, {}))
    assert a == b  # reproducible
    assert set(a["train"]).isdisjoint(a["validation"])
    assert set(a["train"]).isdisjoint(a["test"])
    assert set(a["validation"]).isdisjoint(a["test"])
    assert sorted(sum(a.values(), [])) == subs


def test_both_nights_stay_together():
    inv = fake_inventory(range(78))
    m = build_manifest(inv, DummyCfg)
    check_disjoint(m)
    rec2split = {}
    for name, part in m["splits"].items():
        for rid in part["recording_ids"]:
            rec2split[rid] = name
    for s in range(78):
        assert rec2split[f"SC4{s:02d}1"] == rec2split[f"SC4{s:02d}2"]


def test_no_epoch_level_splitting():
    inv = fake_inventory(range(78))
    m = build_manifest(inv, DummyCfg)
    for name, part in m["splits"].items():
        for rid in part["recording_ids"]:
            assert rid in inv["recordings"]  # whole recordings only
    # every intended recording is assigned somewhere
    total = sum(len(p["recording_ids"]) for p in m["splits"].values())
    assert total == 78 * 2
