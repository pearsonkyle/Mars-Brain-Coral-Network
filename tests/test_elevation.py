"""Tests for the elevation helpers."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from climate.elevation import ElevationGrid, surface_pressure

_spec = importlib.util.spec_from_file_location(
    "fetch_mola", Path(__file__).resolve().parents[1] / "scripts" / "fetch_mola.py"
)
fetch_mola = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch_mola)


def test_bin_mean_handles_uneven_factors_and_nan() -> None:
    a = np.arange(30, dtype=float).reshape(3, 10)
    a[0, 0] = np.nan
    out = fetch_mola.bin_mean(a, 1, 4)
    assert out.shape == (1, 4)
    assert np.isfinite(out).all()
    assert out[0, -1] > out[0, 0]


def test_surface_pressure_scale_height() -> None:
    assert surface_pressure(0.0) == pytest.approx(610.0)
    assert surface_pressure(-11100.0) == pytest.approx(610.0 * np.e)
    assert surface_pressure(np.array([0.0, 5000.0]))[1] < 610.0


def test_elevation_grid_samples_nearest_cell() -> None:
    lat = np.array([45.0, -45.0])
    lon = np.array([-90.0, 90.0])
    grid = ElevationGrid(elevation=np.array([[1.0, 2.0], [3.0, 4.0]]), lat=lat, lon=lon)
    np.testing.assert_allclose(grid.sample(np.array([40.0, -50.0]), np.array([270.0, 80.0])), [1.0, 4.0])
    with pytest.raises(ValueError):
        grid.sample(np.array([95.0]), np.array([0.0]))
