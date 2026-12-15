# Comparing CNN-Based Architectures for Sleep Staging

A project exploring how much temporal context helps automated
sleep staging: a DeepSleepNet-style CNN classifies individual 30 s EEG
epochs, then LSTM, BiLSTM, and Transformer models add neighboring-epoch
context at several window lengths.

EEG sleep staging on **Sleep-EDF Expanded (sleep-edfx 1.0.0), Sleep
Cassette subset** — 153 PSG recordings from 78 subjects, EEG `Fpz-Cz`
@ 100 Hz, expert R&K hypnograms mapped to 5 stages (W/N1/N2/N3/REM).

The project has two parts:

1. **Data preparation** (`data_preparation.ipynb`): downloads the raw
   EDF files, verifies SHA-256, cleans and trims each recording, and
   stores the canonical dataset as one npz per recording plus a fixed
   subject-grouped split.
2. **Modeling** (`cnn_sleep_staging/`): trains and evaluates a
   DeepSleepNet-style CNN epoch encoder alone and with temporal context
   from LSTM, BiLSTM, and Transformer models, at several context-window
   lengths.

## Results

Macro-F1 on the held-out test subjects (full table:
`figures/model_results_summary.csv`):

| Model | Context | Test macro-F1 | Test acc |
|---|---|---|---|
| CNN–BiLSTM | long (r=12) | **0.762** | 0.816 |
| CNN–LSTM | long (r=12) | 0.761 | 0.820 |
| CNN–BiLSTM | short (r=5) | 0.757 | 0.815 |
| CNN–Transformer (bidir) | long (r=12) | 0.753 | 0.811 |
| CNN–LSTM | short (r=5) | 0.751 | 0.813 |
| CNN–Transformer (past-only) | short (r=5) | 0.741 | 0.810 |
| CNN–Transformer (past-only) | long (r=12) | 0.735 | 0.808 |
| CNN–Transformer (bidir) | short (r=5) | 0.734 | 0.809 |
| CNN–BiLSTM | neighbors only (r=1) | 0.723 | 0.796 |
| CNN–LSTM | neighbors only (r=1) | 0.716 | 0.797 |
| CNN–Transformer (bidir) | neighbors only (r=1) | 0.709 | 0.792 |
| CNN–Transformer (past-only) | neighbors only (r=1) | 0.709 | 0.792 |
| CNN baseline | none | 0.671 | 0.725 |

Takeaways: temporal context helps a lot (best ≈ +0.09 macro-F1 over the
CNN), bidirectional models beat past-only ones at the same window, and
longer context mostly helps. All models still struggle on
transition-adjacent epochs (~0.55–0.59 F1 vs ~0.78 on stable epochs).

## Repository layout

| Path | What it is |
|---|---|
| `data_preparation.ipynb` | The entire Part 1 pipeline (download → npz → split → report). You should NOT need to run it — outputs already exist in `data/`. |
| `cnn_sleep_staging/` | Part 2: model code and notebooks (`cnn_training.py`, `datasets.py`, `models/`, `01`–`09` notebooks). See `cnn_sleep_staging/README.md` for run order. |
| `cnn_sleep_staging/data_loading.py` | **The only module model code needs** to read the npz files. Numpy-only; `torch` is optional. |
| `configs/preprocess_config.yaml` | Preprocessing settings the artifacts were produced under (channel, label map, wake-trim, context offsets, split seed). Reference only — don't edit. |
| `docs/deepsleepnet_reference.md` | Verified DeepSleepNet paper/reference-code settings and how our data differs. |
| `figures/` | Result figures + `model_results_summary.csv`. |
| `tests/` | Part 1 correctness tests (`python -m pytest`). |
| `data/` | **All pipeline outputs. NOT in git** (~7 GB raw + ~2 GB npz). See below. |

## `data/` contents (the outputs)

```
data/raw/sleep-cassette/        original EDF files (never modified)
data/inventory/inventory.json   discovered + SHA-256-verified file list
data/processed/<REC>.npz        153 canonical recordings — THIS is the dataset
data/splits/split_manifest.json fixed train/validation/test split
data/model_runs/                checkpoints, predictions, and reports per run
data/reports/report.md/.json    dataset-level report + figures
data/reports/recordings/<REC>.json  per-recording audit (excluded epochs + reasons)
```

## Loading the data (start here)

```python
import sys; sys.path.insert(0, "cnn_sleep_staging")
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

   (The context models in `cnn_sleep_staging/` extend this to r=5 and
   r=12; see `datasets.py`.)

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

## Setup

Python ≥3.9, `pip install -r requirements.txt`. A GPU is recommended
for training. Tests: `python -m pytest`.

To re-run Part 1, execute `data_preparation.ipynb` top-to-bottom (or
`jupyter nbconvert --to notebook --execute --inplace data_preparation.ipynb`).
Everything is resumable and idempotent: verified files and
fingerprint-matching npz outputs are skipped, downloads resume via
`.part` + Range requests, and the split manifest is validated — never
regenerated. Data comes from
[PhysioNet sleep-edfx](https://physionet.org/content/sleep-edfx/1.0.0/).

## License

MIT (see `LICENSE`). Sleep-EDF data is distributed by PhysioNet under
its own terms and is not included in this repository.
