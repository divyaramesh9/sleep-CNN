"""Shared fixtures: synthetic EDF PSG/hypnogram writers (pyedflib)."""

from datetime import datetime

import numpy as np
import pyedflib
import pytest


def write_psg(path, signal_uv, fs=100, record_duration_s=1.0,
              start=datetime(1990, 1, 1, 22, 0, 0), channel="EEG Fpz-Cz"):
    """Minimal PSG EDF with the required EEG channel (plus Pz-Oz decoy)."""
    signal_uv = np.asarray(signal_uv, dtype=np.float64)
    smp_per_rec = int(fs * record_duration_s)
    w = pyedflib.EdfWriter(str(path), 2, pyedflib.FILETYPE_EDF)
    w.setDatarecordDuration(record_duration_s)
    for i, label in enumerate((channel, "EEG Pz-Oz")):
        w.setLabel(i, label)
        w.setPhysicalDimension(i, "uV")
        w.setSamplefrequency(i, smp_per_rec)
        w.setPhysicalMaximum(i, 200.0)
        w.setPhysicalMinimum(i, -200.0)
        w.setDigitalMaximum(i, 32767)
        w.setDigitalMinimum(i, -32768)
    w.setStartdatetime(start)
    n_rec = len(signal_uv) // smp_per_rec
    w.writeSamples([signal_uv[: n_rec * smp_per_rec],
                    np.zeros(n_rec * smp_per_rec)])
    w.close()


def write_hypnogram(path, annotations, record_duration_s=1.0,
                    start=datetime(1990, 1, 1, 22, 0, 0),
                    signal_seconds=None):
    """EDF+ hypnogram: 1 dummy channel + TAL annotations.

    annotations: list of (onset_s, duration_s, description)
    """
    if signal_seconds is None:
        signal_seconds = max(o + d for o, d, _ in annotations) + 60
    n_rec = int(np.ceil(signal_seconds / record_duration_s))
    w = pyedflib.EdfWriter(str(path), 1, pyedflib.FILETYPE_EDFPLUS)
    w.setDatarecordDuration(record_duration_s)
    w.setLabel(0, "dummy")
    w.setPhysicalDimension(0, "uV")
    w.setSamplefrequency(0, 1)
    w.setPhysicalMaximum(0, 1.0)
    w.setPhysicalMinimum(0, -1.0)
    w.setDigitalMaximum(0, 32767)
    w.setDigitalMinimum(0, -32768)
    w.setStartdatetime(start)
    w.writeSamples([np.zeros(n_rec)])
    for onset, dur, desc in annotations:
        w.writeAnnotation(onset, dur, desc)
    w.close()


@pytest.fixture
def cfg():
    from sleepcnn.config import load_config
    return load_config()
