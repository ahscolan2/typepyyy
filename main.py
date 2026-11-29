"""Checkout wrapper for ``python main.py``; delegates to ``typepyyy.main``."""

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from typepyyy.main import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
