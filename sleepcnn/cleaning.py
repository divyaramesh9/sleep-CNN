"""Cleaning steps that operate on the ORIGINAL epoch grid.

The core invariant: excluded epochs leave gaps in the original index axis,
so neighbouring retained epochs are only "adjacent" when their original
indices are consecutive. Blocks and stability metadata are derived from
that property.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .constants import (LABEL_NONE, SLEEP_LABELS, STABILITY_INDETERMINATE,
                        STABILITY_STABLE, STABILITY_TRANSITION)


@dataclass
class WakeTrim:
    applied: bool
    first_orig_idx: Optional[int] = None
    last_orig_idx: Optional[int] = None
    note: Optional[str] = None


def wake_trim_indices(labels: np.ndarray, margin_epochs: int,
                      enabled: bool) -> WakeTrim:
    """Original-index trim bounds around first/last sleep epochs.

    Uses original epoch indices so boundaries reflect real timestamps; they
    are computed before exclusions could compress time. Wake epochs inside
    the window are retained. Recordings without any valid sleep epoch are
    left untrimmed and flagged.
    """
    n = len(labels)
    if not enabled:
        return WakeTrim(applied=False, first_orig_idx=0, last_orig_idx=n - 1,
                        note="disabled")
    sleep = np.flatnonzero(np.isin(labels, list(SLEEP_LABELS)))
    if sleep.size == 0:
        return WakeTrim(applied=False, first_orig_idx=0, last_orig_idx=n - 1,
                        note="no_valid_sleep_epochs")
    lo = max(0, int(sleep[0]) - margin_epochs)
    hi = min(n - 1, int(sleep[-1]) + margin_epochs)
    return WakeTrim(applied=True, first_orig_idx=lo, last_orig_idx=hi)


def assign_block_ids(orig_idx: np.ndarray) -> np.ndarray:
    """Contiguous-block ids: a new block whenever original indices gap > 1."""
    if orig_idx.size == 0:
        return np.empty(0, dtype=np.int32)
    blocks = np.zeros(orig_idx.size, dtype=np.int32)
    blocks[1:] = np.cumsum(np.diff(orig_idx) > 1)
    return blocks


def classify_stability(orig_idx: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Per-epoch stable / transition-adjacent / indeterminate flag.

    For retained, validly-labeled epoch with original index t:

    * transition-adjacent: an available, valid, ORIGINALLY-adjacent epoch
      (t-1 or t+1) has a different stage;
    * stable: both originally-adjacent epochs are valid and share the stage;
    * indeterminate: missing/invalid neighbour(s) prevent classification and
      no observed adjacent change establishes a transition.

    Labels are never compared across gaps (excluded epochs, trim edges) or
    recording boundaries — adjacency is defined purely on original indices,
    independent of any model context length.
    """
    n = len(orig_idx)
    out = np.full(n, STABILITY_INDETERMINATE, dtype=np.int8)
    pos = {int(o): i for i, o in enumerate(orig_idx)}
    for i in range(n):
        t, lab = int(orig_idx[i]), int(labels[i])
        prev_lab = labels[pos[t - 1]] if (t - 1) in pos else None
        next_lab = labels[pos[t + 1]] if (t + 1) in pos else None
        if (prev_lab is not None and prev_lab != lab) or \
           (next_lab is not None and next_lab != lab):
            out[i] = STABILITY_TRANSITION
        elif prev_lab is not None and next_lab is not None \
                and prev_lab == lab and next_lab == lab:
            out[i] = STABILITY_STABLE
        # else: indeterminate
    return out


@dataclass
class ExclusionAudit:
    """Audit manifest rows for epochs removed from supervised targets."""
    rows: List[Dict] = field(default_factory=list)

    def add(self, orig_idx: int, onset_s: float, reason: str,
            covering: Optional[str]) -> None:
        self.rows.append({
            "orig_epoch_idx": int(orig_idx),
            "onset_s": float(onset_s),
            "reason": reason,
            "covering_annotation": covering,
        })

    def reason_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for r in self.rows:
            counts[r["reason"]] = counts.get(r["reason"], 0) + 1
        return counts
