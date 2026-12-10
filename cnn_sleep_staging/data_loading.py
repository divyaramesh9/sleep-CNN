"""Data loading for model-training code — the only module training needs.

Loads the canonical per-recording npz stores produced by
``part1_data_preparation.ipynb``. Each npz holds ONE recording in
chronological order; ``orig_epoch_idx`` is strictly increasing and
``block_id`` marks contiguous runs (excluded epochs leave gaps).

* The loader never mutates the stored arrays: every access returns fresh
  numpy arrays (``np.load`` materializes new memory).
* CNN input convention: ``eeg[:, None, :]`` -> ``[batch, 1, 3000]``
  float32, microvolts.

Window construction for contextual models happens in training code, on
top of this canonical store:

* past-only LSTM   -> target at window END;
* bidirectional    -> target at window CENTRE;
* neighbour identity follows ORIGINAL adjacency — consecutive
  ``orig_epoch_idx`` inside the same ``block_id``;
* missing context needs an explicit validity mask (config
  ``context.boundary_policy = mask``);
* evaluation labels / stability metadata must never be input features.

Context radii (excluding the target): baseline 0, neighbors_only 1,
short 3, long 5 — see ``context_offsets`` below and
``configs/preprocess_config.yaml``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List

import numpy as np

STAGE_NAMES = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}
STABILITY_NAMES = {0: "stable", 1: "transition_adjacent", 2: "indeterminate"}
SPLIT_NAMES = ("train", "validation", "test")

CONTEXT_RADII = {"baseline": 0, "neighbors_only": 1, "short": 3, "long": 5}

ARRAY_KEYS = ("eeg", "labels", "orig_epoch_idx", "start_sample", "onset_s",
              "block_id", "stability", "n_nonfinite")


def context_offsets(direction: str, setting: str) -> List[int]:
    """Exact epoch offsets; 0 is the target. See notebook / config docs."""
    if setting not in CONTEXT_RADII:
        raise KeyError(f"unknown context setting {setting!r}")
    if direction not in ("bidirectional", "past_only"):
        raise KeyError(f"unknown direction {direction!r}")
    r = CONTEXT_RADII[setting]
    return list(range(-r, r + 1)) if direction == "bidirectional" \
        else list(range(-r, 1))


@dataclass
class Recording:
    """Chronological epoch store for one recording."""
    eeg: np.ndarray             # float32 [n_epochs, 3000] uV
    labels: np.ndarray          # int8   [n_epochs]
    orig_epoch_idx: np.ndarray  # int64  [n_epochs]
    start_sample: np.ndarray    # int64  [n_epochs]
    onset_s: np.ndarray         # float64 [n_epochs]
    block_id: np.ndarray        # int32  [n_epochs]
    stability: np.ndarray       # int8   [n_epochs]
    n_nonfinite: np.ndarray     # uint16 [n_epochs]
    meta: dict

    @property
    def n_epochs(self) -> int:
        return len(self.labels)

    @property
    def recording_id(self) -> str:
        return self.meta["recording_id"]

    def cnn_input(self) -> np.ndarray:
        """Epochs as CNN input: [n_epochs, 1, 3000] float32."""
        return self.eeg[:, None, :]

    def torch_batch(self, idx: np.ndarray):
        """Optional PyTorch conversion ([B, 1, 3000]) if torch is installed."""
        import torch

        return torch.from_numpy(self.eeg[idx][:, None, :])


def load_recording(path: str | Path) -> Recording:
    """Load one npz; returns fresh arrays (canonical file never mutated)."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in ARRAY_KEYS}
        meta = json.loads(str(z["meta_json"]))
    assert np.all(np.diff(arrays["orig_epoch_idx"]) > 0), \
        f"{path}: orig_epoch_idx not strictly increasing"
    return Recording(meta=meta, **arrays)


def iter_recordings(processed_dir: str | Path,
                    recording_ids: List[str] = None) -> Iterator[Recording]:
    """Yield recordings in recording-id order (chronological within each)."""
    processed_dir = Path(processed_dir)
    ids = sorted(recording_ids) if recording_ids else \
        sorted(p.stem for p in processed_dir.glob("*.npz"))
    for rid in ids:
        yield load_recording(processed_dir / f"{rid}.npz")


def load_manifest(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def load_split(processed_dir: str | Path, manifest: dict,
               split: str) -> List[Recording]:
    """All recordings of one split; missing files fail loudly."""
    if split not in SPLIT_NAMES:
        raise KeyError(f"split must be one of {SPLIT_NAMES}")
    out = []
    for rid in manifest["splits"][split]["recording_ids"]:
        p = Path(processed_dir) / f"{rid}.npz"
        if not p.exists():
            raise FileNotFoundError(
                f"{rid} in split manifest but not processed: {p}")
        out.append(load_recording(p))
    return out


def describe(recording: Recording) -> dict:
    """Human-readable summary of a loaded recording."""
    u, c = np.unique(recording.labels, return_counts=True)
    return {
        "recording_id": recording.recording_id,
        "subject_id": recording.meta["subject_id"],
        "night": recording.meta["night"],
        "n_epochs": recording.n_epochs,
        "shape": list(recording.eeg.shape),
        "dtype": str(recording.eeg.dtype),
        "units": recording.meta["units"],
        "stage_counts": {STAGE_NAMES[int(k)]: int(v) for k, v in zip(u, c)},
        "n_blocks": int(recording.block_id[-1] + 1),
        "stability_counts": {
            STABILITY_NAMES[int(k)]: int(v)
            for k, v in zip(*np.unique(recording.stability,
                                       return_counts=True))},
    }
