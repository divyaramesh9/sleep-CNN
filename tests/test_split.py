"""Fixed subject-grouped 80/10/10 split."""

import numpy as np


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


def test_counts_78(nb):
    assert nb["allocation_counts"](78, DummyCfg.split_fractions) == \
        {"train": 62, "validation": 8, "test": 8}


def test_counts_other_inventory_rounding_rule(nb):
    c = nb["allocation_counts"](10, DummyCfg.split_fractions)
    assert c == {"train": 8, "validation": 1, "test": 1}
    assert sum(c.values()) == 10


def test_deterministic_and_disjoint(nb):
    subs = list(range(78))
    counts = nb["allocation_counts"](78, {})
    a = nb["assign_subjects"](subs, 42, counts)
    b = nb["assign_subjects"](subs, 42, counts)
    assert a == b
    assert set(a["train"]).isdisjoint(a["validation"])
    assert set(a["train"]).isdisjoint(a["test"])
    assert set(a["validation"]).isdisjoint(a["test"])
    assert sorted(sum(a.values(), [])) == subs


def test_both_nights_stay_together(nb):
    inv = fake_inventory(range(78))
    m = nb["build_manifest"](inv, DummyCfg)
    nb["check_disjoint"](m)
    rec2split = {}
    for name, part in m["splits"].items():
        for rid in part["recording_ids"]:
            rec2split[rid] = name
    for s in range(78):
        assert rec2split[f"SC4{s:02d}1"] == rec2split[f"SC4{s:02d}2"]


def test_no_epoch_level_splitting(nb):
    inv = fake_inventory(range(78))
    m = nb["build_manifest"](inv, DummyCfg)
    for name, part in m["splits"].items():
        for rid in part["recording_ids"]:
            assert rid in inv["recordings"]
    total = sum(len(p["recording_ids"]) for p in m["splits"].values())
    assert total == 78 * 2


def test_real_manifest_matches_deterministic_procedure(nb, cfg):
    """The shipped manifest must equal seed-42 assignment (not regenerated)."""
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / \
        "data" / "splits" / "split_manifest.json"
    if not path.exists():
        pytest.skip("no split manifest on disk")
    stored = json.loads(path.read_text())
    recomputed = nb["assign_subjects"](
        stored["splits"]["train"]["subject_ids"]
        + stored["splits"]["validation"]["subject_ids"]
        + stored["splits"]["test"]["subject_ids"],
        42, stored["counts"])
    assert {k: recomputed[k] for k in recomputed} == \
        {k: stored["splits"][k]["subject_ids"] for k in recomputed}
