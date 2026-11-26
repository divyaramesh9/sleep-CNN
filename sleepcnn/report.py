"""Aggregate per-recording stats + inventory + split into a report.

Produces ``report.json`` (machine-readable counts) and ``report.md``
(handoff document). Optionally renders one illustrative EEG epoch and one
stage timeline when matplotlib is available.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .constants import STAGE_NAMES


def _issue_kind(text: str) -> str:
    """Bucket per-annotation issue strings into comparable issue types."""
    t = re.sub(r"'[^']*'", "<ann>", text)
    t = re.sub(r"[-\d.]+s", "Xs", t)
    t = re.sub(r"\d+", "N", t)
    return t


def gather_stats(audit_dir: str | Path) -> List[dict]:
    """Per-recording stats dicts written next to the audit manifests."""
    stats = []
    for p in sorted(Path(audit_dir).glob("*.json")):
        stats.append(json.loads(p.read_text()))
    return stats


def summarize(inventory: dict, stats: List[dict], manifest: Optional[dict],
              processed_dir: str | Path) -> dict:
    by_status = Counter(s.get("status", "?") for s in stats)
    stage_totals = Counter()
    stability_totals = Counter()
    exclusion_totals = Counter()
    epochs_retained = epochs_excluded = epochs_total = 0
    nonfinite_recs, all_issues = [], Counter()
    per_subject_recs: Dict[int, int] = {}
    eeg_min, eeg_max, eeg_wsum, eeg_wn = [], [], 0.0, 0

    for s in stats:
        if s.get("status") not in ("processed", "skipped_exists"):
            continue
        es = s.get("eeg_stats_uv")
        if es:
            eeg_min.append(es["min"]); eeg_max.append(es["max"])
            eeg_wsum += es["mean"] * s.get("n_epochs_retained", 0)
            eeg_wn += s.get("n_epochs_retained", 0)
        for k, v in s.get("stage_counts", {}).items():
            stage_totals[k] += v
        for k, v in s.get("stability_counts", {}).items():
            stability_totals[k] += v
        for k, v in s.get("exclusion_reasons", {}).items():
            exclusion_totals[k] += v
        epochs_retained += s.get("n_epochs_retained", 0)
        epochs_excluded += s.get("n_epochs_excluded", 0)
        epochs_total += s.get("n_epochs_total", 0)
        per_subject_recs[s["subject_id"]] = \
            per_subject_recs.get(s["subject_id"], 0) + 1
        for iss in s.get("issues", []):
            all_issues[_issue_kind(iss)] += 1

    split_summary = {}
    if manifest:
        labels = _labels_by_recording(processed_dir)
        for name, part in manifest["splits"].items():
            counts = Counter()
            n_epochs = 0
            for rid in part["recording_ids"]:
                for lab in labels.get(rid, []):
                    counts[STAGE_NAMES[int(lab)]] += 1
                    n_epochs += 1
            split_summary[name] = {
                "n_subjects": part["n_subjects"],
                "n_recordings": part["n_recordings"],
                "n_epochs_present": n_epochs,
                "stage_counts": dict(counts),
                "missing_recordings": [
                    r for r in part["recording_ids"] if r not in labels],
            }

    return {
        "inventory": {
            "discovered": inventory["discovered"],
            "expected": inventory["expected"],
            "discrepancy": inventory["discrepancy"],
            "issues": inventory["issues"],
        },
        "processing": {
            "by_status": dict(by_status),
            "epochs_total_grid": epochs_total,
            "epochs_retained": epochs_retained,
            "epochs_excluded": epochs_excluded,
            "stage_counts": dict(stage_totals),
            "stability_counts": dict(stability_totals),
            "exclusion_reasons": dict(exclusion_totals),
            "issue_counts": dict(all_issues),
            "subjects_with_outputs": len(per_subject_recs),
            "eeg_stats_uv": {
                "min": float(min(eeg_min)) if eeg_min else None,
                "max": float(max(eeg_max)) if eeg_max else None,
                "mean": float(eeg_wsum / eeg_wn) if eeg_wn else None,
            },
            "shape_per_recording": "[n_epochs, 3000] float32",
        },
        "splits": split_summary,
    }


def _labels_by_recording(processed_dir: str | Path) -> Dict[str, np.ndarray]:
    out = {}
    for p in sorted(Path(processed_dir).glob("*.npz")):
        with np.load(p, allow_pickle=False) as z:
            out[p.stem] = z["labels"]
    return out


def write_markdown(summary: dict, stats: List[dict], manifest: Optional[dict],
                   path: str | Path, figure_files: List[str]) -> Path:
    inv, proc = summary["inventory"], summary["processing"]
    L = []
    L.append("# Part 1 data-preparation report\n")
    L.append("Dataset: sleep-edfx 1.0.0, Sleep Cassette subset "
             "(EEG Fpz-Cz, 100 Hz, uV, 30 s epochs).\n")
    d, e = inv["discovered"], inv["expected"]
    L.append("## Inventory\n")
    L.append(f"- Discovered: {d['recordings']} recordings / "
             f"{d['subjects']} subjects / {d['files']} files")
    L.append(f"- Expected:   {e['recordings']} recordings / "
             f"{e['subjects']} subjects")
    L.append(f"- Discrepancy: {inv['discrepancy'] or 'none'}")
    if inv["issues"]:
        L.append(f"- Inventory issues: {inv['issues']}")
    L.append("\n## Processing\n")
    L.append(f"- Status counts: {proc['by_status']}")
    L.append(f"- Epochs on original grid: {proc['epochs_total_grid']}")
    L.append(f"- Retained: {proc['epochs_retained']}  "
             f"Excluded: {proc['epochs_excluded']}")
    L.append(f"- Stage counts (retained): {proc['stage_counts']}")
    L.append(f"- Stability counts: {proc['stability_counts']}")
    L.append(f"- Exclusion reasons: {proc['exclusion_reasons']}")
    if proc["issue_counts"]:
        L.append(f"- Issues: {proc['issue_counts']}")
    es = proc.get("eeg_stats_uv") or {}
    L.append(f"\n## Stored signal\n")
    L.append(f"- Per-recording npz: eeg float32 [n_epochs, 3000] in uV, "
             f"100 Hz, no filtering/normalization (calibrated amplitudes)")
    L.append(f"- Global amplitude range (uV): "
             f"min={es.get('min')}, max={es.get('max')}, "
             f"epoch-weighted mean={es.get('mean')}")
    L.append("\n## Splits\n")
    for name, s in summary["splits"].items():
        L.append(f"- {name}: {s['n_subjects']} subjects, "
                 f"{s['n_recordings']} recordings, "
                 f"{s['n_epochs_present']} epochs present, "
                 f"stages {s['stage_counts']}")
        if s["missing_recordings"]:
            L.append(f"  - missing recordings: {s['missing_recordings']}")
    if figure_files:
        L.append("\n## Figures\n")
        for f in figure_files:
            L.append(f"![{f}]({f})")
    L.append("\n## Per-recording table\n")
    L.append("| recording | subject | night | status | kept/total epochs |"
             " blocks | issues |")
    L.append("|---|---|---|---|---|---|---|")
    for s in stats:
        L.append(f"| {s.get('recording_id')} | {s.get('subject_id')} | "
                 f"{s.get('night')} | {s.get('status')} | "
                 f"{s.get('n_epochs_retained','-')}/"
                 f"{s.get('n_epochs_total','-')} | "
                 f"{s.get('n_blocks','-')} | {len(s.get('issues', []))} |")
    path = Path(path)
    path.write_text("\n".join(L) + "\n")
    return path


def make_figures(processed_dir: str | Path, out_dir: str | Path) -> List[str]:
    """One illustrative EEG epoch + one stage timeline (optional)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    from .loader import iter_recordings

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    rec = next(iter_recordings(processed_dir), None)
    if rec is None:
        return made

    i = rec.n_epochs // 2
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(np.arange(rec.eeg.shape[1]) / rec.meta["sampling_rate_hz"],
            rec.eeg[i], lw=0.5)
    ax.set_title(f"{rec.recording_id} epoch {rec.orig_epoch_idx[i]} "
                 f"({STAGE_NAMES[int(rec.labels[i])]}) — uV")
    ax.set_xlabel("s")
    fig.tight_layout()
    p = "example_epoch.png"
    fig.savefig(out_dir / p, dpi=120)
    plt.close(fig)
    made.append(p)

    fig, ax = plt.subplots(figsize=(10, 2.5))
    ax.step(rec.onset_s / 3600.0, rec.labels, where="post", lw=0.8)
    ax.set_yticks(list(STAGE_NAMES), list(STAGE_NAMES.values()))
    ax.invert_yaxis()
    ax.set_title(f"{rec.recording_id} hypnogram (retained epochs)")
    ax.set_xlabel("hours from PSG start")
    fig.tight_layout()
    p = "example_timeline.png"
    fig.savefig(out_dir / p, dpi=120)
    plt.close(fig)
    made.append(p)
    return made
