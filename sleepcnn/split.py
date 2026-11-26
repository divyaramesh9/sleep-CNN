"""The single fixed subject-grouped 80/10/10 split.

Procedure (documented in the manifest and reused by every model, context
setting, dropout probability, and training seed):

1. Take the sorted unique subject ids from the *intended* inventory (all
   subjects discovered in the dataset, whether or not their recordings
   later processed cleanly — nothing is silently dropped).
2. Shuffle once with ``numpy.random.RandomState(seed)``.
3. Allocate contiguous blocks: first ``n_train`` subjects -> train, next
   ``n_val`` -> validation, remaining ``n_test`` -> test.

For the expected 78 subjects the allocation is 62/8/8. If the verified
inventory differs, counts are round(0.8 n), round(0.1 n), and the remainder
goes to test (documented rounding rule).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

SPLIT_NAMES = ("train", "validation", "test")


def allocation_counts(n_subjects: int, fractions: dict) -> Dict[str, int]:
    """Integer subject counts with the documented rounding rule."""
    if n_subjects == 78:
        return {"train": 62, "validation": 8, "test": 8}
    n_train = int(round(n_subjects * fractions["train"]))
    n_val = int(round(n_subjects * fractions["validation"]))
    n_test = n_subjects - n_train - n_val
    return {"train": n_train, "validation": n_val, "test": n_test}


def assign_subjects(subject_ids: List[int], seed: int,
                    counts: Dict[str, int]) -> Dict[str, List[int]]:
    """Deterministic subject -> split assignment."""
    order = np.asarray(sorted(int(s) for s in subject_ids))
    rng = np.random.RandomState(seed)
    order = order[rng.permutation(len(order))]
    n_tr, n_va = counts["train"], counts["validation"]
    return {
        "train": order[:n_tr].tolist(),
        "validation": order[n_tr:n_tr + n_va].tolist(),
        "test": order[n_tr + n_va:].tolist(),
    }


def build_manifest(inventory: dict, cfg) -> dict:
    """Full split manifest: subject + recording membership per split."""
    subjects = inventory["subjects"]
    counts = allocation_counts(len(subjects), cfg.split_fractions)
    assign = assign_subjects(subjects, cfg.split_seed, counts)
    subj_split = {s: name for name, subs in assign.items() for s in subs}

    recs_by_split: Dict[str, List[str]] = {k: [] for k in SPLIT_NAMES}
    for rid, rec in inventory["recordings"].items():
        recs_by_split[subj_split[rec["subject_id"]]].append(rid)
    for v in recs_by_split.values():
        v.sort()

    return {
        "seed": cfg.split_seed,
        "procedure": (
            "sorted unique subject ids shuffled once with "
            "numpy.random.RandomState(seed); contiguous allocation "
            "train/validation/test; grouping strictly by person — every "
            "night and recording of a subject is in the same split"),
        "rounding_rule": (
            "n_train=round(0.8 n), n_validation=round(0.1 n), "
            "remainder->test; hard-coded 62/8/8 for the verified "
            "78-subject inventory"),
        "fractions": cfg.split_fractions,
        "counts": counts,
        "n_subjects_intended": len(subjects),
        "splits": {
            name: {"subject_ids": assign[name],
                   "recording_ids": recs_by_split[name],
                   "n_subjects": len(assign[name]),
                   "n_recordings": len(recs_by_split[name])}
            for name in SPLIT_NAMES
        },
        "notes": (
            "Intended inventory: subjects are members of a split even if "
            "their recordings fail to download/process; failures are "
            "reported in the preparation report, never silently omitted. "
            "Reuse this manifest for every model/context/dropout/seed. "
            "Validation is for model selection; test is reserved for final "
            "evaluation — do not revise membership based on held-out "
            "performance."),
    }


def save_manifest(manifest: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return path


def load_manifest(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def check_disjoint(manifest: dict) -> None:
    """Raise if any subject or recording appears in more than one split."""
    for key in ("subject_ids", "recording_ids"):
        seen = {}
        for name in SPLIT_NAMES:
            for x in manifest["splits"][name][key]:
                if x in seen:
                    raise AssertionError(
                        f"{key} {x!r} in both {seen[x]} and {name}")
                seen[x] = name
