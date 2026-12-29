"""Tests for helpers in scripts/run_freeze_thaw.py."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "run_freeze_thaw", Path(__file__).resolve().parents[1] / "scripts" / "run_freeze_thaw.py"
)
run_freeze_thaw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_freeze_thaw)


def test_deepest_above() -> None:
    depth = np.array([0.0, 0.1, 0.2])
    t_max = np.array([[280.0, 260.0], [275.0, 255.0], [270.0, 250.0]])
    out = run_freeze_thaw.deepest_above(depth, t_max, 273.0)
    assert out[0] == 0.1
    assert np.isnan(out[1])
