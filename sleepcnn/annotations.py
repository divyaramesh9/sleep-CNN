"""Mapping EDF+ hypnogram annotations onto fixed 30 s epoch indices.

Policy (also recorded in the config and report):

* Each epoch covers exactly ``epoch_seconds`` on the PSG timeline.
* An epoch receives a supervised label only when it is *fully* covered by
  exactly one mapped sleep-stage annotation.
* Epochs that are uncovered, partially covered, or overlapped by several
  different stage annotations are excluded from supervised targets and kept
  in the audit manifest with their reason. Movement-time and unscored ('?')
  epochs are likewise excluded with their own reasons.
* Annotations may span many epochs (e.g. a single multi-hour 'Sleep stage W'
  entry) — we expand them per epoch and never assume one entry == one epoch.
* We never truncate signal or labels to whichever is shorter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .constants import EXCLUDED_ANNOTATIONS, LABEL_MAP, LABEL_NONE


@dataclass
class EpochLabels:
    """Per-epoch labeling on the ORIGINAL epoch grid (index = onset/30s)."""
    labels: np.ndarray            # int8 [n_epochs]: 0..4 or LABEL_NONE
    reasons: List[Optional[str]]  # exclusion reason or None per epoch
    covering: List[Optional[str]] # annotation text covering the epoch
    annotation_issues: List[str] = field(default_factory=list)


def label_epochs(onsets_s: np.ndarray, durations_s: np.ndarray,
                 descriptions: List[str], offset_s: float,
                 n_epochs: int, epoch_seconds: int,
                 signal_duration_s: float) -> EpochLabels:
    """Assign a label/exclusion reason to every epoch on the original grid.

    Parameters
    ----------
    onsets_s, durations_s, descriptions
        Hypnogram annotations, onsets relative to the hypnogram file start.
    offset_s
        hypnogram_file_start - psg_file_start, in seconds (see
        ``edfio.annotation_offset``). Added to annotation onsets.
    n_epochs
        Number of complete epochs in the signal.
    """
    labels = np.full(n_epochs, LABEL_NONE, dtype=np.int8)
    reasons: List[Optional[str]] = ["uncovered"] * n_epochs
    covering: List[Optional[str]] = [None] * n_epochs
    issues: List[str] = []

    # For each epoch accumulate the set of covering descriptions and the
    # total covered seconds, then apply the coverage policy once.
    cover_secs = np.zeros(n_epochs, dtype=np.float64)
    desc_sets: List[set] = [set() for _ in range(n_epochs)]

    for onset, dur, desc in zip(onsets_s, durations_s, descriptions):
        start = float(onset) + offset_s
        end = start + float(dur)
        if dur <= 0:
            issues.append(f"nonpositive duration annotation {desc!r} at {onset}s")
            continue
        if dur % epoch_seconds != 0:
            issues.append(
                f"non-epoch-aligned annotation {desc!r}: onset={onset}s "
                f"duration={dur}s (not a multiple of {epoch_seconds}s)"
            )
        if end <= 0 or start >= signal_duration_s:
            issues.append(
                f"annotation {desc!r} at {onset}s outside signal bounds "
                f"[0, {signal_duration_s})s after offset {offset_s}s"
            )
            continue
        if start < 0 or end > signal_duration_s:
            issues.append(
                f"annotation {desc!r} at {onset}s clipped to signal bounds "
                f"after offset {offset_s}s"
            )
        first = max(0, int(np.floor(start / epoch_seconds)))
        last = min(n_epochs - 1, int(np.ceil(end / epoch_seconds)) - 1)
        for e in range(first, last + 1):
            lo, hi = e * epoch_seconds, (e + 1) * epoch_seconds
            ov = min(hi, end) - max(lo, start)
            if ov > 0:
                cover_secs[e] += ov
                desc_sets[e].add(desc)

    for e in range(n_epochs):
        cov, descs = cover_secs[e], desc_sets[e]
        covering[e] = "|".join(sorted(descs)) or None
        if not descs:
            reasons[e] = "uncovered"
        elif len(descs) > 1:
            reasons[e] = "conflicting_annotations"
        elif cov < epoch_seconds - 1e-9:
            reasons[e] = "partial_coverage"
        else:
            (desc,) = tuple(descs)
            if desc in LABEL_MAP:
                labels[e] = LABEL_MAP[desc]
                reasons[e] = None
            elif desc in EXCLUDED_ANNOTATIONS:
                reasons[e] = EXCLUDED_ANNOTATIONS[desc]
            else:
                reasons[e] = f"unmapped_annotation:{desc}"

    return EpochLabels(labels=labels, reasons=reasons,
                       covering=covering, annotation_issues=issues)
