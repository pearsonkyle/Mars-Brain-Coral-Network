"""Tests for scripts/export_web_data.py helpers."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "export_web_data", Path(__file__).resolve().parents[1] / "scripts" / "export_web_data.py"
)
export_web_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export_web_data)


def test_segments_finds_contiguous_runs() -> None:
    lat = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    mask = np.array([False, True, True, False, True, True])
    assert export_web_data.segments(lat, mask) == [[1.0, 2.0], [4.0, 5.0]]
    assert export_web_data.segments(lat, np.zeros(6, bool)) == []


def test_clean_replaces_nan_with_none() -> None:
    assert export_web_data.clean([1.0, float("nan"), 2.123456]) == [1.0, None, 2.1235]
