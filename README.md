# sleep-CNN — Part 1: data preparation

Temporal-context study for EEG sleep staging on **Sleep-EDF Expanded
(sleep-edfx 1.0.0), Sleep Cassette subset** — 153 PSG recordings from 78
subjects, EEG `Fpz-Cz` @ 100 Hz, expert R&K hypnograms.

The pipeline lives in ONE notebook: **`part1_data_preparation.ipynb`**.
It contains every step — inventory, download, epoch extraction,
cleaning, split creation, validation, reporting — as clearly ordered
sections with helper functions defined in-notebook. No models are built.

## Layout

```
part1_data_preparation.ipynb   the entire Part 1 pipeline (run top-to-bottom)
data_loading.py                small reusable loader for model-training code
configs/preprocess_config.yaml channel, labels, trimming, context offsets, split
tests/                         correctness tests (exercise the notebook helpers)
docs/deepsleepnet_reference.md verified paper/reference-code settings
data/                          NOT in git: raw EDF, npz, manifests, reports
```

## Environment

Python ≥3.9, `pip install -r requirements.txt` (verified with Python 3.9,
pyedflib 0.1.42, numpy 2.0). Jupyter only needed to run the notebook.

## How to run

Open `part1_data_preparation.ipynb` and run cells in order. Sections:

| § | Section | Cost | Notes |
|---|---------|------|-------|
| 0 | Setup, paths, canonical constants + config load | cheap | `RECORDING_SUBSET` limits §2–3 to a subset |
| 1 | Inventory: discover/pair/checksum/cross-check | cheap (network) | writes `data/inventory/inventory.json` |
| 2 | Download: resumable + SHA-256 verified | **expensive** first run | skips already-verified files |
| 3 | Prepare: EDF+hypnogram → npz + audit | **expensive** first run | skips existing outputs with matching config fingerprint (`FORCE`) |
| 4 | Split: fixed 62/8/8 subject-grouped | cheap | reuses existing manifest; refuses to overwrite a mismatched one |
| 5 | Validation: npz/split/audit checks | cheap | raises on any problem |
| 6 | Report: report.json + report.md + figures | cheap | |
| 7 | Loading demo via `data_loading.py` | cheap | |

Alternatively execute headlessly:

```bash
jupyter nbconvert --to notebook --execute --inplace part1_data_preparation.ipynb
```

Everything is resumable and idempotent — re-running verifies and skips
existing outputs rather than redoing work (downloads resume via `.part`
files and Range requests; npz outputs carry a config fingerprint; the
split manifest is validated against the deterministic procedure, never
regenerated).

Tests: `python -m pytest` — synthetic EDF end-to-end checks plus
integrity checks over any produced artifacts (skipped if absent).

## Canonical output (per recording `data/processed/SC4ssN.npz`)

| array | dtype | shape | meaning |
|---|---|---|---|
| `eeg` | float32 | [n, 3000] | µV, non-overlapping 30 s epochs, calibrated |
| `labels` | int8 | [n] | W=0 N1=1 N2=2 N3=3(3+4 merged) REM=4 |
| `orig_epoch_idx` | int64 | [n] | index on the original 30 s grid |
| `start_sample` | int64 | [n] | orig_idx × 3000 |
| `onset_s` | float64 | [n] | orig_idx × 30.0 from PSG start |
| `block_id` | int32 | [n] | contiguous-run id (gaps split blocks) |
| `stability` | int8 | [n] | 0 stable / 1 transition-adjacent / 2 indeterminate |
| `n_nonfinite` | uint16 | [n] | non-finite sample count (flagged, kept) |
| `meta_json` | str | — | subject/night/channel/fs/units/config hash/SHA-256s |

Excluded epochs (wake-trimmed, movement, unscored, uncovered, partial,
conflicting) are preserved with reasons + original indices in
`data/reports/recordings/<rec>.json`.

## Temporal integrity contract

Exclusions leave **gaps in `orig_epoch_idx`** — epoch 100 and 102 are NOT
adjacent if 101 was dropped. Never concatenate across subjects, nights,
recordings, or `block_id`s. Canonical data is stored once per recording
(chronological, unshuffled, unbalanced); window construction, masking,
and any sampling belong to later training code. Context offsets (radius
excludes target) are fixed in the notebook/config:

- baseline [0]; neighbors_only [-1,0,1]; short [-3..3]; long [-5..5]
- past-only (LSTM): target at window END, e.g. short [-3,-2,-1,0]
- bidirectional: target at window CENTRE (receives future epochs too —
  comparison is lookback distance, not input count)

## Loading (for the teammate building models)

```python
from data_loading import load_recording, load_manifest, load_split

rec = load_recording("data/processed/SC4001.npz")
X = rec.cnn_input()                    # [n_epochs, 1, 3000] float32 uV
manifest = load_manifest("data/splits/split_manifest.json")
train_recs = load_split("data/processed", manifest, "train")
```

## Verified results (this dataset run)

153/153 recordings processed, 0 failures; 416,424 epochs on the original
grid → **195,469 retained** after ±30 min wake trimming and label
exclusions (W 65,941 / N1 21,522 / N2 69,132 / N3 13,039 / REM 25,835).
Split: 62/8/8 subjects → 122/16/15 recordings → 154,118/23,315/18,036
epochs. All 306 files SHA-256 verified. See `data/reports/report.md`.
