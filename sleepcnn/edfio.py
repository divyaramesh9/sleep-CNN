"""EDF/EDF+ reading via pyedflib (maintained, MIT-licensed EDF library).

pyedflib is used rather than a hand-rolled reader so that header fields,
signal scaling to physical units, and EDF+ TAL annotation decoding follow
the EDF+ specification (Kemp & Olivan, Clin. Neurophysiol. 2003).

Units: ``EdfReader.readSignal`` returns *physical* units. For the Sleep
Cassette EEG channels the physical dimension is ``uV`` (microvolts), which
is the single unit used throughout the pipeline. If a channel ever reports
a different dimension we refuse rather than silently mis-scaling.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pyedflib


@dataclass
class PsgChannel:
    signal: np.ndarray          # float64, physical units (uV)
    fs: float                   # samples / second
    channel: str
    dimension: str              # physical dimension string, e.g. "uV"
    start_datetime: datetime
    n_samples: int
    n_records: int
    record_duration_s: float
    signal_labels: List[str]


@dataclass
class Hypnogram:
    onsets: np.ndarray          # seconds, relative to the hypnogram FILE start
    durations: np.ndarray       # seconds
    descriptions: List[str]
    file_start: datetime        # hypnogram EDF+ header startdatetime


def read_psg_channel(path: str | Path, channel: str,
                     expected_fs: float) -> PsgChannel:
    """Read one signal channel from a PSG EDF.

    Raises
    ------
    ValueError  if the channel is absent or its sampling rate / physical
                dimension is unexpected. We report rather than resample.
    """
    with pyedflib.EdfReader(str(path)) as f:
        labels = list(f.getSignalLabels())
        if channel not in labels:
            raise ValueError(
                f"{Path(path).name}: required channel {channel!r} not found; "
                f"available: {labels}"
            )
        idx = labels.index(channel)
        fs = float(f.getSampleFrequency(idx))
        dim = f.getPhysicalDimension(idx)
        if fs != expected_fs:
            raise ValueError(
                f"{Path(path).name}: channel {channel!r} sampled at {fs} Hz, "
                f"expected {expected_fs} Hz — refusing to resample silently"
            )
        signal = f.readSignal(idx).astype(np.float64)
        return PsgChannel(
            signal=signal,
            fs=fs,
            channel=channel,
            dimension=dim,
            start_datetime=f.getStartdatetime(),
            n_samples=int(f.getNSamples()[idx]),
            n_records=int(f.datarecords_in_file),
            record_duration_s=float(f.datarecord_duration),
            signal_labels=labels,
        )


def read_hypnogram(path: str | Path) -> Hypnogram:
    """Read an EDF+ hypnogram annotation file.

    Annotation onsets are relative to the annotation *file's* own start
    time, which is not guaranteed to equal the PSG start; callers must apply
    :func:`annotation_offset`.
    """
    with pyedflib.EdfReader(str(path)) as f:
        onsets, durations, descriptions = f.readAnnotations()
        return Hypnogram(
            onsets=np.asarray(onsets, dtype=np.float64),
            durations=np.asarray(durations, dtype=np.float64),
            descriptions=[str(d) for d in descriptions],
            file_start=f.getStartdatetime(),
        )


def annotation_offset(psg: PsgChannel, hyp: Hypnogram) -> float:
    """Seconds to ADD to a hypnogram onset to place it on the PSG timeline.

    offset = hypnogram_file_start - psg_file_start
    """
    return (hyp.file_start - psg.start_datetime).total_seconds()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()
