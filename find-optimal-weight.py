from __future__ import annotations

import sys
from pathlib import Path

# Allow direct execution via `python find-optimal-weight.py` even without editable install.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from find_optimal_weight.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
