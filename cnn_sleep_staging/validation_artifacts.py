"""Save the final model and validation outputs for one experiment."""

import csv
import json
from datetime import datetime, timezone
from uuid import uuid4

import torch

from .paths import run_folder

from .data_loading import STAGE_NAMES


def save_validation_run(data_dir, model, settings, manifest_path, val_records,
                        predictions, final_epoch, overall, groups, history):
    actual, predicted, stability = predictions
    count = sum(record.n_epochs for record in val_records)
    if not count == len(actual) == len(predicted) == len(stability):
        raise ValueError("Validation predictions do not match the number of recorded epochs.")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"seed_{settings['seed']}_{timestamp}_{uuid4().hex[:8]}"
    path = run_folder(data_dir / "model_runs", settings["architecture"]) / run_id
    path.mkdir(parents=True, exist_ok=False)

    torch.save({
        **settings,
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "manifest_path": str(manifest_path),
        "stage_names": STAGE_NAMES,
        "final_epoch": final_epoch,
    }, path / "checkpoint.pt")
    (path / "validation_metrics.json").write_text(json.dumps({
        "settings": settings,
        "final_epoch": final_epoch,
        "overall": overall,
        "by_stability": groups,
        "history": history,
    }, indent=2) + "\n")

    with (path / "validation_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["recording_id", "orig_epoch_idx", "actual", "predicted", "stability"])
        cursor = 0
        for record in val_records:
            end = cursor + record.n_epochs
            writer.writerows(zip(
                [record.recording_id] * record.n_epochs, record.orig_epoch_idx,
                actual[cursor:end], predicted[cursor:end], stability[cursor:end],
            ))
            cursor = end
    return path
