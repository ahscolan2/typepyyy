"""Checkout wrapper for ``python gui.py``; delegates to ``typepyyy.gui``."""

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from typepyyy.gui import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
