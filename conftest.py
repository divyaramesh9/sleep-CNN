# Ensures the repo root and cnn_sleep_staging are on sys.path so
# `import data_loading` and `import cnn_sleep_staging` both work.
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for path in (ROOT, ROOT / "cnn_sleep_staging"):
    sys.path.insert(0, str(path))
