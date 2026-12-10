from pathlib import Path

RENAMED_RUNS = {
    "deepsleepnet_cnn": "cnn_baseline",
    "weighted_bilstm_v1": "cnn_bilstm_weighted",
}


def resolve_saved_path(value, runs):
    """Rebase an existing result path after moving the project."""
    path = Path(value).expanduser()
    if "model_runs" not in path.parts:
        return path
    suffix = list(path.parts[path.parts.index("model_runs") + 1:])
    if not suffix:
        return runs
    old_name = suffix[0]
    suffix[0] = RENAMED_RUNS.get(old_name, old_name)
    migrated = runs.joinpath(*suffix)
    legacy = runs.joinpath(old_name, *suffix[1:])
    if not migrated.exists() and legacy.exists():
        return legacy
    return migrated


def run_folder(runs, name):
    return runs / RENAMED_RUNS.get(name, name)


def resume_settings_match(saved, current, runs):
    saved = dict(saved)
    current = dict(current)
    for settings in (saved, current):
        if settings.get("cnn_path"):
            settings["cnn_path"] = resolve_saved_path(settings["cnn_path"], runs).resolve()
    return saved == current


def baseline_checkpoint(data_dir, override=None, *, required=True):
    import hashlib
    import torch

    runs = data_dir / "model_runs"
    if override:
        return str(resolve_saved_path(override, runs))
    if not required:
        return None

    folders = [runs / "cnn_baseline", runs / "deepsleepnet_cnn"]
    manifest_hash = hashlib.sha256(
        (data_dir / "splits" / "split_manifest.json").read_bytes()
    ).hexdigest()
    for folder in folders:
        reference = folder / "progress_1078a79e28" / "epoch_035.pt"
        if reference.is_file():
            saved = torch.load(reference, map_location="cpu", weights_only=True)
            if saved["settings"]["split_hash"] == manifest_hash:
                return str(reference)

    candidates = []
    for folder in folders:
        for progress in folder.glob("progress_*"):
            checkpoints = sorted(progress.glob("epoch_*.pt"))
            if not checkpoints:
                continue
            saved = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)
            if saved["settings"]["split_hash"] != manifest_hash:
                continue
            history = {row["epoch"]: row for row in saved["history"]}
            for checkpoint in checkpoints:
                epoch = int(checkpoint.stem.split("_")[-1])
                score = history[epoch]["validation"]["macro_f1"]
                candidates.append((score, -epoch, str(checkpoint)))
    if candidates:
        return max(candidates)[2]
    raise FileNotFoundError("Train the baseline CNN or set CNN_CHECKPOINT to a compatible checkpoint.")
