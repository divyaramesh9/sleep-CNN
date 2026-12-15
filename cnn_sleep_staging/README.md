# CNN sleep staging

Part 2: model training and evaluation. The notebooks and their Python
modules live in this package; they read the canonical npz recordings and
fixed split produced by `../data_preparation.ipynb` (in `data/`).

## Modules

| File | What it is |
|---|---|
| `data_loading.py` | Numpy-only loader for the npz recordings, split manifest, and context offsets. The only module model code needs. |
| `datasets.py` | Window/mask construction and PyTorch datasets for the contextual models (radii r=1, r=5, r=12). |
| `models/` | `plain_cnn.py` (DeepSleepNet-style epoch CNN), `encoder.py` (shared CNN encoder + LSTM/BiLSTM wrappers), `context_transformer.py`. |
| `cnn_training.py` | Shared training loop helpers. |
| `early_stopping.py`, `metrics.py`, `temporal_context.py`, `validation_artifacts.py`, `paths.py` | Training/eval utilities; `paths.py` also rebases legacy run-folder names (see below). |

## Existing results

Run folders live in `data/model_runs/`. Two older folder names are still
resolved for compatibility — `paths.py` maps them automatically:

| Old folder | New folder |
|---|---|
| `deepsleepnet_cnn` | `cnn_baseline` |
| `weighted_bilstm_v1` | `cnn_bilstm_weighted` |

## Run order

| Notebook | What it does |
|---|---|
| 01 | Train the baseline CNN |
| 02 | Train the CNN–LSTM |
| 03 | Train the CNN–BiLSTM |
| 04 | Train the CNN–Transformer |
| 05a | Evaluate the CNN and recurrent models |
| 05b | Evaluate the Transformers and combine results with 05a |
| 06 | Evaluate immediate-neighbor masking |
| 07 | Analyze sleep-stage errors and transitions from saved predictions |
| 08 | Train and evaluate the three weighted BiLSTM variants |
| 09 | Regenerate the figures in `../figures/` |

If you already have the completed evaluation outputs, you can start at
06 or 07. Notebook 08 uses the unweighted BiLSTM predictions from 05a
for its held-out comparison. Notebook 09 writes into `figures/`.

Start Jupyter in the project root or in `cnn_sleep_staging/`. For a
different working directory, set `CNN_SLEEP_PROJECT_DIR` to the absolute
path of the project root before running setup. The notebooks use
PyTorch, NumPy, pandas, Matplotlib, and scikit-learn; a GPU is
recommended for full training. They also run on Colab — the setup cell
mounts Drive when `CNN_SLEEP_PROJECT_DIR` points there.

The context notebooks default to the original epoch-35 CNN checkpoint
when it exists for the current split. Otherwise they select the saved
CNN checkpoint with the best validation macro-F1 on that split. You can
set `CNN_CHECKPOINT` to choose a specific checkpoint. Set `REPORT_DIRS`
in 05a or 05b if multiple completed reports exist for a configuration.
Set `RESUME_PATHS` in the training notebooks when continuing a run.
