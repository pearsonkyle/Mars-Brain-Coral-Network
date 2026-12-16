"""The wavelength measurement now lives in the brainterrain package (python/src/brainterrain/cells.py).

This module re-exports it so the cellsize scripts and earlier imports keep working.
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    from brainterrain import cells as _cells
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))
    from brainterrain import cells as _cells

globals().update({k: v for k, v in vars(_cells).items() if not k.startswith("__")})
