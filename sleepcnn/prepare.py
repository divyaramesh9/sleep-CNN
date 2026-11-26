"""Per-recording preparation: EDF + hypnogram -> chronological .npz store.

Each recording yields ONE canonical npz — independent of model, context
length, or future dropout settings:

    eeg            float32 [n_epochs, epoch_samples]   (uV)
    labels         int8    [n_epochs]                  (0..4, valid only)
    orig_epoch_idx int64   [n_epochs]                  (original 30 s grid)
    start_sample   int64   [n_epochs]                  (orig_idx * 3000)
    onset_s        float64 [n_epochs]                  (orig_idx * 30.0)
    block_id       int32   [n_epochs]                  (gaps -> new block)
    stability      int8    [n_epochs]                  (0 stable,1 trans,2 indet)
    n_nonfinite    uint16  [n_epochs]
    meta_json      str                                (recording metadata)

Excluded epochs live only in the per-recording audit JSON, with original
indices + reasons. Processing is idempotent: an existing npz whose config
fingerprint matches is skipped unless ``force=True``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from .annotations import label_epochs
from .cleaning import (ExclusionAudit, assign_block_ids, classify_stability,
                       wake_trim_indices)
from .constants import LABEL_NONE, STAGE_NAMES, STABILITY_NAMES
from .edfio import annotation_offset, read_hypnogram, read_psg_channel, sha256_file


def process_recording(rec: dict, raw_dir: str | Path,
                      processed_dir: str | Path, audit_dir: str | Path,
                      cfg, force: bool = False) -> dict:
    """Prepare one paired recording. Returns the per-recording stats dict."""
    raw_dir, processed_dir, audit_dir = (Path(raw_dir), Path(processed_dir),
                                         Path(audit_dir))
    rid = rec["recording_id"]
    out_npz = processed_dir / f"{rid}.npz"
    audit_json = audit_dir / f"{rid}.json"
    fp = cfg.fingerprint()

    if out_npz.exists() and not force:
        try:
            meta = json.loads(str(np.load(out_npz, allow_pickle=False)
                                  ["meta_json"]))
            if meta.get("config_fingerprint") == fp:
                return {"recording_id": rid, "status": "skipped_exists"}
            return _fail(rec, "config_fingerprint_mismatch",
                         "existing npz was produced with a different "
                         "configuration; rerun with --force")
        except Exception:
            pass  # unreadable -> rebuild

    stats = {"recording_id": rid, "subject_id": rec["subject_id"],
             "night": rec["night"], "status": "processed", "issues": []}
    try:
        psg = read_psg_channel(raw_dir / rec["psg_file"], cfg.channel,
                               cfg.sampling_rate_hz)
        hyp = read_hypnogram(raw_dir / rec["hypnogram_file"])
    except Exception as e:
        return _fail(rec, "read_error", str(e))

    if psg.dimension != cfg.units:
        stats["issues"].append(
            f"physical dimension {psg.dimension!r} != configured {cfg.units!r}")

    offset_s = annotation_offset(psg, hyp)
    stats["annotation_offset_s"] = offset_s
    if abs(offset_s - round(offset_s)) > 1e-6:
        stats["issues"].append(
            f"non-integer annotation offset {offset_s}s")
    if abs(offset_s) > cfg.epoch_seconds:
        stats["issues"].append(
            f"large annotation offset {offset_s}s — verify pairing")

    epoch_samp = cfg.epoch_samples
    n_epochs = psg.n_samples // epoch_samp
    tail = psg.n_samples - n_epochs * epoch_samp
    if tail:
        stats["issues"].append(f"dropped {tail} tail samples (< 1 epoch)")
    stats["n_samples"] = psg.n_samples
    stats["signal_duration_s"] = psg.n_samples / psg.fs
    stats["n_epochs_total"] = n_epochs

    el = label_epochs(hyp.onsets, hyp.durations, hyp.descriptions,
                      offset_s, n_epochs, cfg.epoch_seconds,
                      psg.signal.size / psg.fs)
    stats["issues"].extend(el.annotation_issues)
    stats["n_annotation_entries"] = int(len(hyp.onsets))

    # ---- wake trimming on the ORIGINAL grid ---------------------------
    trim = wake_trim_indices(el.labels, cfg.wake_trim_margin_epochs,
                             cfg.wake_trim_enabled)
    stats["wake_trim"] = {
        "enabled": cfg.wake_trim_enabled,
        "margin_epochs": cfg.wake_trim_margin_epochs,
        "applied": trim.applied,
        "first_orig_idx": trim.first_orig_idx,
        "last_orig_idx": trim.last_orig_idx,
        "note": trim.note,
    }
    if trim.note == "no_valid_sleep_epochs":
        stats["issues"].append("no valid sleep epochs; left untrimmed")

    # ---- select retained epochs + audit exclusions --------------------
    audit = ExclusionAudit()
    keep = []
    for e in range(n_epochs):
        in_window = trim.first_orig_idx <= e <= trim.last_orig_idx
        if el.reasons[e] is None and in_window:
            keep.append(e)
        elif el.reasons[e] is None:
            audit.add(e, e * cfg.epoch_seconds, "wake_trimmed",
                      el.covering[e])
        elif in_window:
            audit.add(e, e * cfg.epoch_seconds, el.reasons[e],
                      el.covering[e])
        else:
            audit.add(e, e * cfg.epoch_seconds,
                      f"wake_trimmed+{el.reasons[e]}", el.covering[e])

    orig_idx = np.asarray(keep, dtype=np.int64)
    n_kept = orig_idx.size
    stats["n_epochs_retained"] = int(n_kept)
    stats["n_epochs_excluded"] = int(n_epochs - n_kept)
    stats["exclusion_reasons"] = audit.reason_counts()

    if n_kept == 0:
        stats["status"] = "failed"
        stats["error"] = "no retained epochs"
        _write_audit(audit_json, rec, stats, audit)
        return stats

    sig = psg.signal[: n_epochs * epoch_samp].reshape(n_epochs, epoch_samp)
    eeg = sig[orig_idx].astype(np.float32)
    nonfinite = (~np.isfinite(eeg)).sum(axis=1).astype(np.uint16)
    if int(nonfinite.sum()):
        stats["issues"].append(
            f"{int((nonfinite > 0).sum())} epochs contain nonfinite samples "
            f"({int(nonfinite.sum())} samples); flagged, kept")

    labels = el.labels[orig_idx].astype(np.int8)
    block_id = assign_block_ids(orig_idx)
    stability = classify_stability(orig_idx, labels)
    stats["n_blocks"] = int(block_id[-1] + 1)
    stats["stability_counts"] = {
        STABILITY_NAMES[int(k)]: int(v)
        for k, v in zip(*np.unique(stability, return_counts=True))}
    stats["stage_counts"] = {
        STAGE_NAMES[int(k)]: int(v)
        for k, v in zip(*np.unique(labels, return_counts=True))}
    stats["eeg_stats_uv"] = {
        "min": float(np.nanmin(eeg)), "max": float(np.nanmax(eeg)),
        "mean": float(np.nanmean(eeg)), "std": float(np.nanstd(eeg)),
    }

    meta = {
        "recording_id": rid,
        "subject_id": rec["subject_id"],
        "night": rec["night"],
        "channel": cfg.channel,
        "sampling_rate_hz": cfg.sampling_rate_hz,
        "epoch_seconds": cfg.epoch_seconds,
        "units": cfg.units,
        "normalization": cfg.normalization,
        "config_version": cfg.config_version,
        "config_fingerprint": fp,
        "psg_file": rec["psg_file"],
        "psg_sha256": rec["psg_sha256"],
        "psg_sha256_local": sha256_file(raw_dir / rec["psg_file"]),
        "hypnogram_file": rec["hypnogram_file"],
        "hypnogram_sha256": rec["hypnogram_sha256"],
        "hypnogram_sha256_local": sha256_file(raw_dir / rec["hypnogram_file"]),
        "psg_start_datetime": str(psg.start_datetime),
        "hypnogram_start_datetime": str(hyp.file_start),
        "annotation_offset_s": offset_s,
        "cnn_input_shape": "[batch, 1, %d]" % epoch_samp,
    }

    processed_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz,
             eeg=eeg, labels=labels, orig_epoch_idx=orig_idx,
             start_sample=orig_idx * epoch_samp,
             onset_s=orig_idx.astype(np.float64) * cfg.epoch_seconds,
             block_id=block_id, stability=stability,
             n_nonfinite=nonfinite,
             meta_json=np.array(json.dumps(meta)))
    _write_audit(audit_json, rec, stats, audit)
    return stats


def _write_audit(path: Path, rec: dict, stats: dict,
                 audit: ExclusionAudit) -> None:
    """Per-recording audit manifest: full stats + every excluded epoch."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = dict(stats)
    doc["excluded_epochs"] = audit.rows
    path.write_text(json.dumps(doc, indent=2))


def _fail(rec: dict, status: str, error: str) -> dict:
    return {"recording_id": rec["recording_id"],
            "subject_id": rec.get("subject_id"),
            "night": rec.get("night"),
            "status": status, "error": error, "issues": [error]}


def prepare_all(inventory: dict, raw_dir, processed_dir, audit_dir, cfg,
                recording_ids=None, force: bool = False, progress=print):
    """Process all (or selected) paired recordings in recording-id order."""
    wanted = set(recording_ids) if recording_ids else None
    results = {}
    for rid, rec in inventory["recordings"].items():
        if wanted and rid not in wanted:
            continue
        if rec["pairing_status"] != "paired":
            results[rid] = _fail(rec, "skipped", rec["pairing_status"])
            continue
        psg = Path(raw_dir) / rec["psg_file"]
        hyp = Path(raw_dir) / rec["hypnogram_file"]
        if not (psg.exists() and hyp.exists()):
            results[rid] = _fail(rec, "skipped", "files not downloaded")
            continue
        stats = process_recording(rec, raw_dir, processed_dir, audit_dir,
                                  cfg, force=force)
        results[rid] = stats
        progress(f"{rid}: {stats['status']} "
                 f"({stats.get('n_epochs_retained', '-')} epochs)")
    return results
