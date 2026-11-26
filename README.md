# sleep-CNN — Part 1: data preparation

Temporal-context study for EEG sleep staging on **Sleep-EDF Expanded
(sleep-edfx 1.0.0), Sleep Cassette subset** — 153 PSG recordings from 78
subjects, EEG `Fpz-Cz` @ 100 Hz, expert R&K hypnograms.

Part 1 produces a canonical per-recording epoch store plus the fixed
subject-grouped 80/10/10 split that every later model/context/dropout
experiment reuses. **No models are implemented here.**

## Layout

```
configs/preprocess_config.yaml   channel, labels, trimming, context offsets, split
sleepcnn/                        pipeline package
  constants.py     canonical label map + context offset definitions
  inventory.py     listing -> pairing (SC4ssN) -> checksums -> inventory.json
  download.py      resumable download + official SHA-256 verification
  edfio.py         pyedflib wrappers (channel, hypnogram, file-start offset)
  annotations.py   annotation -> epoch labels + coverage/exclusion policy
  cleaning.py      wake trim, contiguous-block ids, stability metadata
  prepare.py       per-recording -> data/processed/<rec>.npz + audit JSON
  split.py         fixed 62/8/8 subject-grouped manifest (seed 42)
  loader.py        chronological Recording loader ([B,1,3000] helper)
  report.py        report.json + report.md + example figures
  cli.py           `python -m sleepcnn <command>`
tests/                           synthetic + real-data checks (pytest)
docs/deepsleepnet_reference.md   verified paper/reference-code settings
data/                            NOT in git: raw EDF, npz, manifests, reports
```

## Environment

Python ≥3.9, `pip install -r requirements.txt` (verified with Python 3.9,
pyedflib 0.1.42, numpy 2.0).

## Reproduce everything

```bash
pip install -r requirements.txt
python -m sleepcnn inventory            # discovers/pairs 153 recs -> data/inventory/
python -m sleepcnn download             # resumable; verifies SHA-256SUMS
python -m sleepcnn prepare              # -> data/processed/*.npz + audit JSONs
python -m sleepcnn split                # -> data/splits/split_manifest.json
python -m sleepcnn report               # -> data/reports/report.{json,md} + PNGs
python -m pytest                        # synthetic + real-data checks
python -m sleepcnn smoke                # 3-recording end-to-end check
python -m sleepcnn describe SC4001      # inspect one recording
```

`download`/`prepare` accept `--recordings SC4001 SC4002 ...`; `prepare` is
idempotent (skips outputs whose config fingerprint matches; `--force`
rebuilds; a changed config is *detected*, not silently reused).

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
(chronological, unshuffled, unbalanced); window construction, masking, and
any sampling belong to later training code. Context offsets (radius
excludes target) are fixed in `constants.py` / config:

- baseline [0]; neighbors_only [-1,0,1]; short [-3..3]; long [-5..5]
- past-only (LSTM): target at window END, e.g. short [-3,-2,-1,0]
- bidirectional: target at window CENTRE (receives future epochs too —
  comparison is lookback distance, not input count)

## Loading (for the teammate building models)

```python
from sleepcnn.loader import load_recording, load_split
from sleepcnn.split import load_manifest

rec = load_recording("data/processed/SC4001.npz")
X = rec.cnn_input()                    # [n_epochs, 1, 3000] float32 uV
manifest = load_manifest("data/splits/split_manifest.json")
train_recs = load_split("data/processed", manifest, "train")
```

## Verified results (this run)

153/153 recordings processed, 0 failures; 416,424 epochs on the original
grid → **195,469 retained** after ±30 min wake trimming and label
exclusions (W 65,941 / N1 21,522 / N2 69,132 / N3 13,039 / REM 25,835).
Split: 62/8/8 subjects → 122/16/15 recordings → 154,118/23,315/18,036
epochs. All 306 files SHA-256 verified. See `data/reports/report.md`.
