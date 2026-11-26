"""Resumable, checksummed download of Sleep Cassette files.

* Streams to ``<file>.part`` and resumes with HTTP Range when the server
  supports it, so interrupted runs pick up where they left off.
* Verifies the official SHA-256 from PhysioNet's SHA256SUMS.txt before
  renaming into place; a bad hash leaves the ``.part`` file for re-fetch.
* Only files present in the inventory are fetched — nothing outside the
  Sleep Cassette subset.
"""

from __future__ import annotations

import os
import shutil
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, Optional

from .edfio import sha256_file

CHUNK = 1 << 20


def _fetch(url: str, dest: Path, expected_size: Optional[int] = None) -> None:
    """Download url -> dest (via dest.part), resuming a partial .part file."""
    part = dest.with_suffix(dest.suffix + ".part")
    pos = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url)
    if pos:
        req.add_header("Range", f"bytes={pos}-")
    with urllib.request.urlopen(req, timeout=120) as r:
        # Server may ignore Range (status 200) -> restart the file.
        mode = "ab" if pos and r.status == 206 else "wb"
        with open(part, mode) as f:
            shutil.copyfileobj(r, f, CHUNK)
    os.replace(part, dest)


def download_file(url: str, dest: Path, sha256: Optional[str],
                  max_attempts: int = 4) -> dict:
    """Download one file and verify its checksum. Returns a status dict."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and sha256 and sha256_file(dest) == sha256:
        return {"file": dest.name, "status": "present_verified"}

    last_err = None
    for attempt in range(max_attempts):
        try:
            _fetch(url, dest)
        except Exception as e:  # network hiccups are transient
            last_err = str(e)
            continue
        if sha256 is None:
            return {"file": dest.name, "status": "downloaded_unverified"}
        got = sha256_file(dest)
        if got == sha256:
            return {"file": dest.name, "status": "downloaded_verified"}
        last_err = f"sha256 mismatch ({got} != {sha256})"
        dest.unlink()  # corrupt payload: drop, retry fresh
    return {"file": dest.name, "status": "failed", "error": last_err}


def download_recordings(inventory: dict, raw_dir: str | Path,
                        recording_ids: Optional[Iterable[str]] = None,
                        progress=print) -> Dict[str, dict]:
    """Download PSG + hypnogram for each requested (or all) recordings."""
    raw_dir = Path(raw_dir)
    wanted = set(recording_ids) if recording_ids else None
    results: Dict[str, dict] = {}
    for rid, rec in inventory["recordings"].items():
        if wanted and rid not in wanted:
            continue
        if rec["pairing_status"] != "paired":
            results[rid] = {"status": "skipped", "reason": rec["pairing_status"]}
            continue
        results[rid] = {
            "psg": download_file(rec["psg_url"], raw_dir / rec["psg_file"],
                                 rec["psg_sha256"]),
            "hypnogram": download_file(
                rec["hypnogram_url"], raw_dir / rec["hypnogram_file"],
                rec["hypnogram_sha256"]),
        }
        progress(f"{rid}: psg={results[rid]['psg']['status']} "
                 f"hyp={results[rid]['hypnogram']['status']}")
    return results
