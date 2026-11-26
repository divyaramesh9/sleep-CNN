# Agent notes

- **Tests**: `python -m pytest` from repo root (all should pass; ~1 s, fully
  synthetic EDFs via pyedflib).
- **Pipeline CLI**: `python -m sleepcnn <inventory|download|prepare|split|
  report|smoke|describe>` — see README for order. Everything is idempotent;
  outputs carry a config fingerprint.
- **Environment**: conda `base` (Python 3.9) has all deps incl. torch.
- **Data**: `data/` is gitignored (~7 GB raw + ~2 GB npz). Raw files are
  never modified; downloads resume via `.part` files and verify SHA-256.
- **Conventions**: canonical constants (labels, context offsets) live in
  `sleepcnn/constants.py`; `configs/preprocess_config.yaml` must agree
  (validated). Keep new code in the small flat `sleepcnn/` package.
- **Scope**: Part 1 = data prep only. No models, no neighbor dropout, no
  sweeps — those are later parts.
