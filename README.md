# sleep-CNN

EEG sleep staging on **Sleep-EDF Expanded (sleep-edfx 1.0.0), Sleep
Cassette subset** — 153 PSG recordings from 78 subjects, EEG `Fpz-Cz`
@ 100 Hz, expert R&K hypnograms mapped to 5 stages (W/N1/N2/N3/REM).

**Status: Part 1 (data preparation) is done and verified.** The data is
fully downloaded, cleaned, split, and stored as per-recording npz files.
Part 2 — building and training the models — starts from
`data_loading.py` and the npz files described below. No re-preprocessing
is needed.

## Files

| Path | What it is |
|---|---|
| `part1_data_preparation.ipynb` | The entire Part 1 pipeline (download → npz → split → report). You should NOT need to run it — outputs already exist in `data/`. |
| `data_loading.py` | **The only module model code needs.** Loads npz recordings, splits, and context offsets. Numpy-only; `torch` is optional. |
| `configs/preprocess_config.yaml` | Preprocessing settings the artifacts were produced under (channel, label map, wake-trim, context offsets, split seed). Reference only — don't edit. |
| `docs/deepsleepnet_reference.md` | Verified DeepSleepNet paper/reference-code settings and how our data differs — read this before implementing the model. |
| `tests/` | Part 1 correctness tests (`python -m pytest`). |
| `data/` | **All pipeline outputs. NOT in git** (~7 GB raw + ~2 GB npz). See below. |

## `data/` contents (the outputs)

```
data/raw/sleep-cassette/        original EDF files (never modified)
data/inventory/inventory.json   discovered + SHA-256-verified file list
data/processed/<REC>.npz        153 canonical recordings — THIS is the dataset
data/splits/split_manifest.json fixed train/validation/test split
data/reports/report.md/.json    dataset-level report + figures
data/reports/recordings/<REC>.json  per-recording audit (excluded epochs + reasons)
```

## Loading the data (start here)

```python
from data_loading import (load_recording, load_manifest, load_split,
                          iter_recordings, context_offsets, describe)

manifest = load_manifest("data/splits/split_manifest.json")
train_recs = load_split("data/processed", manifest, "train")
val_recs   = load_split("data/processed", manifest, "validation")
test_recs  = load_split("data/processed", manifest, "test")

rec = train_recs[0]                    # one Recording
X = rec.cnn_input()                    # [n_epochs, 1, 3000] float32, microvolts
y = rec.labels                         # int8, W=0 N1=1 N2=2 N3=3 REM=4
```

### npz schema (one file = one recording, chronological order)

| array | dtype | shape | meaning |
|---|---|---|---|
| `eeg` | float32 | [n, 3000] | µV, non-overlapping 30 s epochs, calibrated (no filtering, no normalization) |
| `labels` | int8 | [n] | W=0 N1=1 N2=2 N3=3 (3+4 merged) REM=4 |
| `orig_epoch_idx` | int64 | [n] | index on the original 30 s grid — **has gaps** |
| `start_sample` | int64 | [n] | `orig_epoch_idx × 3000` |
| `onset_s` | float64 | [n] | `orig_epoch_idx × 30.0` from PSG start |
| `block_id` | int32 | [n] | contiguous-run id; gaps split blocks |
| `stability` | int8 | [n] | 0 stable / 1 transition-adjacent / 2 indeterminate |
| `n_nonfinite` | uint16 | [n] | non-finite sample count (flagged, kept in data) |
| `meta_json` | str | — | subject_id, night, channel, fs, units, SHA-256s of source files |

## Rules that matter for model code

1. **Excluded epochs leave real gaps.** Epoch 100 and 102 are NOT
   temporally adjacent if 101 was dropped. Neighbors must be defined by
   **consecutive `orig_epoch_idx` within the same `block_id`** — never by
   adjacent rows in the array.

2. **Never concatenate across recordings, subjects, nights, or
   `block_id`s.** Each npz is an independent chronological stream; hidden
   state / context must not cross those boundaries.

3. **The split is fixed — reuse it for every experiment.** Subject-grouped
   (all recordings of a person stay together), seed 42, 62/8/8 subjects →
   122/16/15 recordings. Validation = model selection; test = final
   evaluation only. Do not regenerate or reshuffle it.

4. **Context windows** (radius excludes the target epoch) are defined in
   the config and available via `context_offsets(direction, setting)`:
   - settings: `baseline` r=0, `neighbors_only` r=1, `short` r=3, `long` r=5
   - `past_only` (unidirectional LSTM): target at window **end**, e.g.
     short = [-3,-2,-1,0]
   - `bidirectional`: target at window **centre**, e.g.
     short = [-3..3] — receives future epochs too, so short-vs-long
     compares lookback *distance*, not input count.
   - `boundary_policy = mask`: missing context near block edges gets an
     explicit validity mask; edge target epochs are kept.

5. **`stability`, `n_nonfinite`, and labels are metadata — never input
   features.** `stability` is for evaluation analyses (e.g. scoring
   transition-adjacent epochs separately).

6. **Signals are unnormalized µV.** If the model needs learned
   normalization, fit statistics on **train subjects only**.

7. **Canonical data is stored once.** Window construction, masking, and
   batching all happen in training code on top of `data_loading.py`;
   nothing window-specific was baked into the npz files.

## Dataset facts (verified on this run)

- 153/153 recordings processed, 0 failures; all 306 source files
  SHA-256 verified.
- 416,424 epochs on the original grid → **195,469 retained** after
  ±30 min wake trimming and label exclusions
  (W 65,941 / N1 21,522 / N2 69,132 / N3 13,039 / REM 25,835).
- Split: 154,118 / 23,315 / 18,036 epochs (train/val/test).
- Per-recording details: `data/reports/recordings/<REC>.json`;
  dataset summary: `data/reports/report.md`.

## If you ever need to re-run Part 1

Python ≥3.9, `pip install -r requirements.txt`, then run
`part1_data_preparation.ipynb` top-to-bottom (or
`jupyter nbconvert --to notebook --execute --inplace part1_data_preparation.ipynb`).
Everything is resumable and idempotent: verified files and
fingerprint-matching npz outputs are skipped, downloads resume via
`.part` + Range requests, and the split manifest is validated — never
regenerated.

Tests: `python -m pytest`.
