"""data_loading module behavior + integrity of shipped artifacts.

Artifact checks skip cleanly when data/ is absent (e.g. fresh clone).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from data_loading import (context_offsets, describe, iter_recordings,
                          load_manifest, load_recording, load_split)

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
SPLIT = ROOT / "data" / "splits" / "split_manifest.json"
AUDITS = ROOT / "data" / "reports" / "recordings"

needs_data = pytest.mark.skipif(
    not PROCESSED.exists() or not any(PROCESSED.glob("*.npz")),
    reason="processed data not present")


def test_cnn_input_shape(tmp_path):
    eeg = np.random.randn(5, 3000).astype(np.float32)
    np.savez(tmp_path / "X.npz",
             eeg=eeg, labels=np.zeros(5, np.int8),
             orig_epoch_idx=np.arange(5), start_sample=np.arange(5) * 3000,
             onset_s=np.arange(5) * 30.0, block_id=np.zeros(5, np.int32),
             stability=np.zeros(5, np.int8),
             n_nonfinite=np.zeros(5, np.uint16),
             meta_json=np.array(json.dumps({"recording_id": "X"})))
    r = load_recording(tmp_path / "X.npz")
    assert r.cnn_input().shape == (5, 1, 3000)
    assert r.recording_id == "X"


@needs_data
def test_every_npz_satisfies_invariants():
    files = sorted(PROCESSED.glob("*.npz"))
    assert len(files) == 153
    for p in files:
        with np.load(p) as z:
            oi, bi, lab, eeg = (z["orig_epoch_idx"], z["block_id"],
                                z["labels"], z["eeg"])
            assert eeg.shape[1] == 3000 and eeg.dtype == np.float32
            assert np.all(np.diff(oi) > 0)
            assert eeg.shape[0] == len(oi) == len(lab) == len(bi)
            assert lab.min() >= 0 and lab.max() <= 4
            assert np.array_equal(
                bi, np.concatenate([[0], np.cumsum(np.diff(oi) > 1)]))


@needs_data
def test_manifest_disjoint_and_audit_present():
    m = load_manifest(SPLIT)
    seen = {}
    for name in ("train", "validation", "test"):
        for s in m["splits"][name]["subject_ids"]:
            assert s not in seen, f"subject {s} in {seen[s]} and {name}"
            seen[s] = name
    assert {n: m["splits"][n]["n_subjects"] for n in m["splits"]} == \
        {"train": 62, "validation": 8, "test": 8}
    for p in PROCESSED.glob("*.npz"):
        assert (AUDITS / f"{p.stem}.json").exists(), p.stem


@needs_data
def test_load_split_chronological_and_fresh():
    m = load_manifest(SPLIT)
    recs = load_split(PROCESSED, m, "validation")
    assert len(recs) == m["splits"]["validation"]["n_recordings"]
    for r in recs:
        assert np.all(np.diff(r.orig_epoch_idx) > 0)
    r = recs[0]
    r.eeg[:] = 0.0
    again = load_recording(PROCESSED / f"{r.recording_id}.npz")
    assert not np.all(again.eeg == 0.0)


@needs_data
def test_describe_report_consistency():
    r = next(iter_recordings(PROCESSED))
    d = describe(r)
    assert d["n_epochs"] == r.n_epochs
    assert d["shape"] == [r.n_epochs, 3000]
