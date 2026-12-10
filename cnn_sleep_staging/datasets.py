"""Build PyTorch datasets on top of the project's Part 1 recording loader."""

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset, TensorDataset

from .data_loading import STAGE_NAMES, iter_recordings, load_manifest


def load_split_manifest(data_dir):
    path = data_dir / "splits" / "split_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"No split manifest at {path}. Upload split_manifest.json from Part 1 "
            "or set DATA_DIR_OVERRIDE to the correct data folder."
        )
    manifest = load_manifest(path)
    splits = manifest["splits"]
    if set(splits["train"]["subject_ids"]) & set(splits["validation"]["subject_ids"]):
        raise ValueError("Training and validation subjects overlap in the split manifest.")
    return manifest


def load_recordings(processed_dir, manifest, split, limit=None):
    ids = manifest["splits"][split]["recording_ids"]
    if limit is not None:
        ids = ids[:limit]
    if not ids:
        raise ValueError(f"The {split} split has no recordings.")
    missing = [rid for rid in ids if not (processed_dir / f"{rid}.npz").is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} processed {split} recordings in {processed_dir}: "
            f"{', '.join(missing[:5])}. Run Part 1 through Section 3."
        )
    return list(iter_recordings(processed_dir, ids))


def epoch_dataset(recordings):
    return ConcatDataset([
        TensorDataset(
            torch.from_numpy(rec.cnn_input()),
            torch.as_tensor(rec.labels, dtype=torch.long),
            torch.as_tensor(rec.stability, dtype=torch.long),
        )
        for rec in recordings
    ])

def balanced_indices(labels, seed):
    """Keep every original example, then add duplicates up to the majority count."""
    rng = np.random.default_rng(seed)
    classes = [np.flatnonzero(labels == stage) for stage in np.unique(labels)]
    largest = max(map(len, classes))
    return np.concatenate([
        np.concatenate([indices, rng.choice(
            indices, size=largest - len(indices), replace=True
        )])
        for indices in classes
    ])



def make_epoch_loader(records, batch_size, *, training=False, seed=42,
                      require_all_classes=True):
    dataset = epoch_dataset(records)
    if len(dataset) == 0:
        raise ValueError("Each split needs at least one retained epoch.")
    if training:
        labels = np.concatenate([record.labels for record in records])
        present = set(labels.tolist())
        if require_all_classes and present != set(STAGE_NAMES):
            raise ValueError(f"Expected all five training stages, found {sorted(present)}.")
        indices = balanced_indices(labels, seed)
        dataset = Subset(dataset, indices.tolist())
    generator = torch.Generator().manual_seed(seed) if training else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=training,
                      generator=generator, num_workers=0)
