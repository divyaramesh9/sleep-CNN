"""Dataset inventory for the Sleep Cassette subset of sleep-edfx 1.0.0.

Discovery sources (recorded in the inventory file):

* PhysioNet static file listing of ``sleep-cassette/``
* ``SHA256SUMS.txt`` (official checksums)
* ``SC-subjects.xls`` (subject / night metadata cross-check)

Pairing is by *recording identity* ``SC4ssN`` (first six filename
characters: study prefix ``SC4``, two-digit subject ``ss``, one-digit night
``N``), never by sorted-list position. Files are parsed strictly; anything
unexpected is reported rather than forced into the expected counts.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

FILENAME_RE = re.compile(r"SC[0-9A-Za-z.\-]+\.edf")
# e.g. SC4001E0-PSG.edf / SC4001EC-Hypnogram.edf, SC4261F0 / SC4261FM
# rec id = SC4 + 2-digit subject + 1-digit night; chars 7-8 are cohort /
# technician letters and differ between PSG and hypnogram of one recording.
REC_RE = re.compile(r"^(SC4\d{3})[A-Z0-9]{2}-(PSG|Hypnogram)\.edf$")

EXPECTED_RECORDINGS = 153
EXPECTED_SUBJECTS = 78


def recording_id(filename: str) -> Optional[str]:
    m = REC_RE.match(filename)
    return m.group(1) if m else None


def parse_ids(rec_id: str) -> dict:
    """SC4ssN -> subject id (int of ss) and night (int of N)."""
    m = re.match(r"^SC4(\d{2})(\d)$", rec_id)
    if not m:
        raise ValueError(f"unexpected recording id {rec_id!r}")
    return {"subject_id": int(m.group(1)), "night": int(m.group(2))}


@dataclass
class InventoryEntry:
    recording_id: str
    subject_id: int
    night: int
    psg_file: Optional[str] = None
    hypnogram_file: Optional[str] = None
    psg_sha256: Optional[str] = None
    hypnogram_sha256: Optional[str] = None
    pairing_status: str = "unpaired"
    issues: List[str] = field(default_factory=list)


def fetch_listing(base_url: str, subset: str) -> List[str]:
    """Filenames from the PhysioNet directory listing page."""
    url = f"{base_url}{subset}/"
    html = urllib.request.urlopen(url, timeout=60).read().decode("utf-8", "replace")
    return sorted(set(FILENAME_RE.findall(html)))


def fetch_sha256sums(base_url: str) -> Dict[str, str]:
    text = urllib.request.urlopen(
        f"{base_url}SHA256SUMS.txt", timeout=60).read().decode()
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2:
            out[parts[1]] = parts[0]
    return out


def read_subjects_xls(path: str | Path) -> "Dict[tuple, dict]":
    """SC-subjects.xls -> {(subject_id, night): row-dict}."""
    import pandas as pd

    df = pd.read_excel(path)
    table = {}
    for _, r in df.iterrows():
        table[(int(r["subject"]), int(r["night"]))] = {
            "age": int(r["age"]),
            "sex_F1": int(r["sex (F=1)"]),
            "lights_off": str(r["LightsOff"]),
        }
    return table


def build_inventory(cfg, meta_dir: str | Path,
                    listing: Optional[List[str]] = None,
                    sha_map: Optional[Dict[str, str]] = None) -> dict:
    """Assemble the machine-readable inventory dict.

    ``listing`` / ``sha_map`` may be injected for tests/offline use;
    otherwise they are fetched from PhysioNet.
    """
    meta_dir = Path(meta_dir)
    if listing is None:
        listing = fetch_listing(cfg.base_url, cfg.subset)
    if sha_map is None:
        sha_map = fetch_sha256sums(cfg.base_url)

    entries: Dict[str, InventoryEntry] = {}
    issues: List[str] = []
    for fname in listing:
        m = REC_RE.match(fname)
        if not m:
            issues.append(f"unparsable filename in listing: {fname}")
            continue
        rec_id, kind = m.group(1), m.group(2)
        ids = parse_ids(rec_id)
        e = entries.setdefault(rec_id, InventoryEntry(
            recording_id=rec_id, subject_id=ids["subject_id"],
            night=ids["night"]))
        rel = f"{cfg.subset}/{fname}"
        sha = sha_map.get(rel)
        if kind == "PSG":
            if e.psg_file is not None:
                e.issues.append(f"duplicate PSG: {e.psg_file} and {fname}")
            e.psg_file, e.psg_sha256 = fname, sha
        else:
            if e.hypnogram_file is not None:
                e.issues.append(f"duplicate hypnogram: {e.hypnogram_file} and {fname}")
            e.hypnogram_file, e.hypnogram_sha256 = fname, sha

    for e in entries.values():
        e.pairing_status = ("paired" if e.psg_file and e.hypnogram_file
                            else "missing_partner")
        if e.pairing_status != "paired":
            e.issues.append(e.pairing_status)
        if e.psg_sha256 is None or e.hypnogram_sha256 is None:
            e.issues.append("missing official sha256")

    # Cross-check against SC-subjects.xls when present.
    xls_path = meta_dir / "SC-subjects.xls"
    subjects_meta = {}
    if xls_path.exists():
        subjects_meta = read_subjects_xls(xls_path)
        inv_pairs = {(e.subject_id, e.night) for e in entries.values()}
        xls_pairs = set(subjects_meta)
        for p in sorted(inv_pairs - xls_pairs):
            issues.append(f"recording {p} absent from SC-subjects.xls")
        for p in sorted(xls_pairs - inv_pairs):
            issues.append(f"SC-subjects.xls subject-night {p} has no files")
    else:
        issues.append("SC-subjects.xls not present for cross-check")

    subjects = sorted({e.subject_id for e in entries.values()})
    discrepancy = []
    if len(entries) != EXPECTED_RECORDINGS:
        discrepancy.append(
            f"{len(entries)} recordings vs expected {EXPECTED_RECORDINGS}")
    if len(subjects) != EXPECTED_SUBJECTS:
        discrepancy.append(
            f"{len(subjects)} subjects vs expected {EXPECTED_SUBJECTS}")

    return {
        "dataset": {"name": "sleep-edfx", "version": cfg.dataset_version,
                    "subset": cfg.subset, "base_url": cfg.base_url},
        "sources": {
            "listing": f"{cfg.base_url}{cfg.subset}/",
            "sha256sums": f"{cfg.base_url}SHA256SUMS.txt",
            "subjects_xls": f"{cfg.base_url}SC-subjects.xls",
        },
        "expected": {"recordings": EXPECTED_RECORDINGS,
                     "subjects": EXPECTED_SUBJECTS},
        "discovered": {"recordings": len(entries),
                       "subjects": len(subjects),
                       "files": len(listing)},
        "discrepancy": discrepancy,
        "issues": issues,
        "subjects": subjects,
        "subjects_meta": {f"{s}-{n}": v for (s, n), v in subjects_meta.items()},
        "recordings": {
            rid: {
                "recording_id": e.recording_id,
                "subject_id": e.subject_id,
                "night": e.night,
                "psg_file": e.psg_file,
                "hypnogram_file": e.hypnogram_file,
                "psg_url": f"{cfg.base_url}{cfg.subset}/{e.psg_file}",
                "hypnogram_url": f"{cfg.base_url}{cfg.subset}/{e.hypnogram_file}",
                "psg_sha256": e.psg_sha256,
                "hypnogram_sha256": e.hypnogram_sha256,
                "pairing_status": e.pairing_status,
                "issues": e.issues,
            } for rid, e in sorted(entries.items())
        },
    }


def save_inventory(inv: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(inv, indent=2, sort_keys=True))
    return path


def load_inventory(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
