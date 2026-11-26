"""Loading and validation of the preprocessing configuration."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import constants

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "configs" / "preprocess_config.yaml"
)


@dataclass
class PrepConfig:
    config_version: str
    channel: str
    sampling_rate_hz: float
    epoch_seconds: int
    units: str
    normalization: str
    filtering: str
    label_map: dict
    excluded_annotations: dict
    wake_trim_enabled: bool
    wake_trim_margin_minutes: float
    context_radii: dict
    context_offsets: dict
    split_seed: int
    split_counts: dict
    split_fractions: dict
    base_url: str
    subset: str
    dataset_version: str
    raw: dict = field(repr=False, default_factory=dict)

    @property
    def epoch_samples(self) -> int:
        return int(round(self.epoch_seconds * self.sampling_rate_hz))

    @property
    def wake_trim_margin_epochs(self) -> int:
        return int(round(self.wake_trim_margin_minutes * 60 / self.epoch_seconds))

    def fingerprint(self) -> str:
        """Stable hash of the canonical config dict (detects stale outputs)."""
        blob = json.dumps(self.raw, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()


def _validate(raw: dict) -> None:
    """Fail loudly if the config file contradicts canonical constants."""
    if raw["labels"]["map"] != constants.LABEL_MAP:
        raise ValueError("config labels.map disagrees with constants.LABEL_MAP")
    if dict(raw["labels"]["exclude"]) != constants.EXCLUDED_ANNOTATIONS:
        raise ValueError("config labels.exclude disagrees with constants")
    if dict(raw["context"]["radii"]) != constants.CONTEXT_RADII:
        raise ValueError("config context.radii disagrees with constants")
    for direction, settings in raw["context"]["offsets"].items():
        for setting, offsets in settings.items():
            if offsets != constants.context_offsets(direction, setting):
                raise ValueError(
                    f"config context.offsets.{direction}.{setting} disagrees "
                    "with constants.context_offsets"
                )
    if raw["signal"]["channel"] != "EEG Fpz-Cz":
        raise ValueError("config must require channel 'EEG Fpz-Cz'")


def load_config(path: str | Path | None = None) -> PrepConfig:
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(path.read_text())
    _validate(raw)
    sig, ctx, spl = raw["signal"], raw["context"], raw["split"]
    return PrepConfig(
        config_version=str(raw["config_version"]),
        channel=sig["channel"],
        sampling_rate_hz=float(sig["sampling_rate_hz"]),
        epoch_seconds=int(sig["epoch_seconds"]),
        units=str(sig["units"]),
        normalization=str(sig["normalization"]),
        filtering=str(sig["filtering"]),
        label_map=dict(raw["labels"]["map"]),
        excluded_annotations=dict(raw["labels"]["exclude"]),
        wake_trim_enabled=bool(raw["wake_trim"]["enabled"]),
        wake_trim_margin_minutes=float(raw["wake_trim"]["margin_minutes"]),
        context_radii=dict(ctx["radii"]),
        context_offsets=ctx["offsets"],
        split_seed=int(spl["seed"]),
        split_counts=dict(spl["counts"]),
        split_fractions=dict(spl["fractions"]),
        base_url=raw["dataset"]["base_url"],
        subset=raw["dataset"]["subset"],
        dataset_version=str(raw["dataset"]["version"]),
        raw=raw,
    )
