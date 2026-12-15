# Agent notes

- **Pipeline**: lives in `data_preparation.ipynb` — edit pipeline
  code in the notebook's `# --- nb:defs ---` cells; `# --- nb:run ---`
  cells do the work. Run top-to-bottom or
  `jupyter nbconvert --to notebook --execute --inplace ...`.
- **Training-facing module**: `cnn_sleep_staging/data_loading.py` is
  the ONLY module kept for model code; keep it small and
  dependency-light (numpy only). `conftest.py` puts
  `cnn_sleep_staging/` on `sys.path` so tests can `import data_loading`.
- **Tests**: `python -m pytest`. Tests execute the notebook's defs cells
  directly (no duplicated logic) plus synthetic-EDF end-to-end checks and
  artifact integrity checks (skipped when `data/` is absent).
- **Environment**: conda `base` (Python 3.9) has all deps incl. torch,
  jupyter/nbconvert, nbformat.
- **Data**: `data/` is gitignored (~7 GB raw + ~2 GB npz). Raw files are
  never modified; downloads resume via `.part` + Range; outputs carry a
  config fingerprint; the split manifest is deterministic (seed 42,
  62/8/8 subjects) — never regenerate it just because code moved.
- **Part 2**: model code + notebooks live in `cnn_sleep_staging/`
  (CNN baseline, LSTM/BiLSTM/Transformer context models). Notebooks
  must stay free of absolute local paths and Colab user metadata —
  scrub outputs before committing.
