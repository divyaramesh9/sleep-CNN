"""End-to-end: synthetic EDF pair -> npz -> loader invariants."""

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from sleepcnn.config import load_config
from sleepcnn.constants import (LABEL_NONE, STABILITY_INDETERMINATE,
                                STABILITY_STABLE, STABILITY_TRANSITION)
from sleepcnn.loader import load_recording
from sleepcnn.prepare import process_recording

from conftest import write_hypnogram, write_psg

FS, EPOCH_S = 100, 30
N_EPOCHS = 160
PSG_START = datetime(1990, 5, 1, 22, 0, 0)


def _make_rec(tmp_path, hyp_offset_s=0.0):
    """160-epoch recording: W..W N1*10 M N2*9 W....

    epoch layout:  0-69 W | 70-79 N1 | 80 Movement | 81-89 N2 | 90-159 W
    """
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(exist_ok=True)
    rng = np.random.RandomState(0)
    signal = rng.randn(N_EPOCHS * EPOCH_S * FS) * 20.0
    psg_path = raw_dir / "SC4001E0-PSG.edf"
    write_psg(psg_path, signal, fs=FS, start=PSG_START)

    # annotation onsets are relative to the hypnogram FILE start, which we
    # deliberately start `hyp_offset_s` earlier than the PSG to exercise
    # offset correction: PSG-time T -> hypnogram-onset T - offset.
    hyp_start = PSG_START + timedelta(seconds=hyp_offset_s)
    hyp_path = raw_dir / "SC4001EC-Hypnogram.edf"
    bounds = [(0, 2100, "Sleep stage W"), (2100, 300, "Sleep stage 1"),
              (2400, 30, "Movement time"), (2430, 270, "Sleep stage 2"),
              (2700, 2100, "Sleep stage W")]
    anns = [(o - hyp_offset_s, d, s) for o, d, s in bounds]
    write_hypnogram(hyp_path, anns, start=hyp_start,
                    signal_seconds=N_EPOCHS * EPOCH_S + abs(hyp_offset_s))
    rec = {"recording_id": "SC4001", "subject_id": 0, "night": 1,
           "psg_file": psg_path.name, "hypnogram_file": hyp_path.name,
           "psg_sha256": "x", "hypnogram_sha256": "y",
           "pairing_status": "paired"}
    return rec, raw_dir, signal


def test_end_to_end_pipeline(tmp_path, cfg):
    rec, raw_dir, signal = _make_rec(tmp_path)
    stats = process_recording(rec, raw_dir, tmp_path / "proc",
                              tmp_path / "audit", cfg)
    assert stats["status"] == "processed", stats
    assert stats["annotation_offset_s"] == pytest.approx(0.0)

    # trim [70-60, 89+60] = [10, 149]; epoch 80 excluded (movement)
    expected = [e for e in range(10, 150) if e != 80]
    r = load_recording(tmp_path / "proc" / "SC4001.npz")
    assert r.orig_epoch_idx.tolist() == expected
    assert r.eeg.shape == (len(expected), 3000)
    assert r.eeg.dtype == np.float32

    # sample-level alignment: every row equals the ORIGINAL signal slice
    for i, e in enumerate(r.orig_epoch_idx):
        ref = signal[e * 3000:(e + 1) * 3000].astype(np.float32)
        # tolerance covers EDF 16-bit quantization (±200 uV / 2^16 ~ 0.006)
        assert np.allclose(r.eeg[i], ref, atol=0.02)
        assert r.start_sample[i] == e * 3000
        assert r.onset_s[i] == e * 30.0

    # exclusion preserved original indices: no false adjacency across 80
    b79 = r.block_id[r.orig_epoch_idx.tolist().index(79)]
    b81 = r.block_id[r.orig_epoch_idx.tolist().index(81)]
    assert b79 != b81
    # stability around the gap is indeterminate, never gap-jumped
    s79 = r.stability[r.orig_epoch_idx.tolist().index(79)]
    s81 = r.stability[r.orig_epoch_idx.tolist().index(81)]
    assert s79 == STABILITY_INDETERMINATE
    assert s81 == STABILITY_INDETERMINATE
    # W->N1 boundary epoch 70 is transition-adjacent
    s70 = r.stability[r.orig_epoch_idx.tolist().index(70)]
    assert s70 == STABILITY_TRANSITION
    # interior N1 epochs are stable
    s75 = r.stability[r.orig_epoch_idx.tolist().index(75)]
    assert s75 == STABILITY_STABLE

    # excluded epoch preserved in audit with reason + original index
    audit = json.loads((tmp_path / "audit" / "SC4001.json").read_text())
    rows = {x["orig_epoch_idx"]: x for x in audit["excluded_epochs"]}
    assert rows[80]["reason"] == "movement"
    assert rows[0]["reason"] == "wake_trimmed"

    # rerun is idempotent; a different config fingerprint is detected
    stats2 = process_recording(rec, raw_dir, tmp_path / "proc",
                               tmp_path / "audit", cfg)
    assert stats2["status"] == "skipped_exists"
    cfg2 = load_config()
    cfg2.raw["signal"]["epoch_seconds"] = 20  # changes fingerprint
    stats3 = process_recording(rec, raw_dir, tmp_path / "proc",
                               tmp_path / "audit", cfg2)
    assert stats3["status"] == "config_fingerprint_mismatch"


def test_annotation_file_offset_is_applied(tmp_path, cfg):
    # hypnogram file starts 60 s EARLIER than the PSG: its onset 60 ==
    # PSG t=0, so offset = -60 must be subtracted before labeling.
    rec, raw_dir, signal = _make_rec(tmp_path, hyp_offset_s=-60.0)
    stats = process_recording(rec, raw_dir, tmp_path / "proc",
                              tmp_path / "audit", cfg)
    assert stats["status"] == "processed", stats
    assert stats["annotation_offset_s"] == pytest.approx(-60.0)
    r = load_recording(tmp_path / "proc" / "SC4001.npz")
    # identical labeling as the zero-offset case
    assert r.orig_epoch_idx.tolist() == [e for e in range(10, 150) if e != 80]


def test_loader_returns_fresh_arrays(tmp_path, cfg):
    rec, raw_dir, _ = _make_rec(tmp_path)
    process_recording(rec, raw_dir, tmp_path / "proc",
                      tmp_path / "audit", cfg)
    p = tmp_path / "proc" / "SC4001.npz"
    r1 = load_recording(p)
    r1.eeg[:] = -999.0
    r2 = load_recording(p)
    assert not np.all(r2.eeg == -999.0)  # canonical store untouched


def test_missing_channel_fails_loudly(tmp_path, cfg):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    psg = raw_dir / "SC4001E0-PSG.edf"
    write_psg(psg, np.zeros(3000 * 10), channel="EEG Pz-Oz")
    # rename channel label trick: our writer writes channel + "EEG Pz-Oz";
    # passing channel="EEG Pz-Oz" gives labels ["EEG Pz-Oz", "EEG Pz-Oz"]
    hyp = raw_dir / "SC4001EC-Hypnogram.edf"
    write_hypnogram(hyp, [(0, 300, "Sleep stage W")])
    rec = {"recording_id": "SC4001", "subject_id": 0, "night": 1,
           "psg_file": psg.name, "hypnogram_file": hyp.name,
           "psg_sha256": "x", "hypnogram_sha256": "y",
           "pairing_status": "paired"}
    stats = process_recording(rec, raw_dir, tmp_path / "proc",
                              tmp_path / "audit", cfg)
    assert stats["status"] == "read_error"
    assert "EEG Fpz-Cz" in stats["error"]
