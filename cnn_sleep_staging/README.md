# CNN sleep staging

Put this folder in `Final Project/` next to `data/`. It contains the notebooks and their Python modules, including a copy of the EEG data loader. Your existing root-level `data_loading.py` can stay in place for shared work.

## Existing results

Rename these folders inside `data/model_runs/`.

| Old folder | New folder |
|---|---|
| `deepsleepnet_cnn` | `cnn_baseline` |
| `weighted_bilstm_v1` | `cnn_bilstm_weighted` |

Keep `data/processed/`, `data/splits/`, and the other run folders in place. Leave the contents of the two renamed folders intact. The notebooks resolve old checkpoint paths against the current project, and keep the original baseline model identifier in saved tables and metadata for compatibility.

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

If you already have the completed evaluation outputs, you can start at 06 or 07. Notebook 08 uses the unweighted BiLSTM predictions from 05a for its held-out comparison.

In Colab, the notebook setup mounts Drive and points to the original project location. Locally, start Jupyter in the project root or in `cnn_sleep_staging/`. For a different working directory or Drive location, set `CNN_SLEEP_PROJECT_DIR` to the absolute path of the project root before running setup. The notebooks use PyTorch, NumPy, pandas, Matplotlib, and scikit-learn. A GPU is recommended for full training.

The context notebooks default to the original epoch-35 CNN checkpoint when it exists for the current split. Otherwise they select the saved CNN checkpoint with the best validation macro-F1 on that split. You can set `CNN_CHECKPOINT` to choose a specific checkpoint. Set `REPORT_DIRS` in 05a or 05b if multiple completed reports exist for a configuration. Set `RESUME_PATHS` in the training notebooks when continuing a run.

The baseline CNN, LSTM, and Transformer training notebooks were absent from the three Drive archives. Their replacements use the previously saved workspace versions. The other six notebooks and the Python files use the supplied Drive copies.
