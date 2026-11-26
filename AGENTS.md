# Agent notes

- **Pipeline**: lives in `part1_data_preparation.ipynb` — edit pipeline
  code in the notebook's `# --- nb:defs ---` cells; `# --- nb:run ---`
  cells do the work. Run top-to-bottom or
  `jupyter nbconvert --to notebook --execute --inplace ...`.
- **Training-facing module**: `data_loading.py` is the ONLY module kept
  for model code; keep it small and dependency-light (numpy only).
- **Tests**: `python -m pytest`. Tests execute the notebook's defs cells
  directly (no duplicated logic) plus synthetic-EDF end-to-end checks and
  artifact integrity checks (skipped when `data/` is absent).
- **Environment**: conda `base` (Python 3.9) has all deps incl. torch,
  jupyter/nbconvert, nbformat.
- **Data**: `data/` is gitignored (~7 GB raw + ~2 GB npz). Raw files are
  never modified; downloads resume via `.part` + Range; outputs carry a
  config fingerprint; the split manifest is deterministic (seed 42,
  62/8/8 subjects) — never regenerate it just because code moved.
- **Scope**: Part 1 = data prep only. No models, no neighbor dropout, no
  sweeps — those are later parts.
