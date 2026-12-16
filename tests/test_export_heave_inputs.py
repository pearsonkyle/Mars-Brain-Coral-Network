"""Tests for site/scripts/export_heave_inputs.py (pure functions only)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "site" / "scripts"))

import export_heave_inputs as ex


def _row(region: str, lo: float, hi: float, km2: float, rocks: int) -> dict[str, str]:
    return {
        "region": region,
        "bin_lo_m": str(lo),
        "bin_hi_m": str(hi),
        "terrain_km2": str(km2),
        "n_rocks": str(rocks),
    }


def test_ridge_trough_is_density_above_over_density_below() -> None:
    rows = [
        _row("brain_coral", -1.05, -0.9, 2.0, 200),  # trough: 100 per km2
        _row("brain_coral", -0.15, 0.0, 50.0, 9999),
        _row("brain_coral", 0.9, 1.05, 1.0, 300),  # ridge: 300 per km2
        _row("brain_coral", 1.05, 1.2, 1.0, 300),
        _row("outside", -1.05, -0.9, 1.0, 50),
        _row("outside", 0.9, 1.05, 1.0, 50),
    ]
    got = ex.ridge_trough(rows, "brain_coral", limit_m=0.9)
    assert got["ratio"] == pytest.approx(3.0)
    assert got["ridge_share"] == pytest.approx(2.0 / 54.0)
    assert got["trough_share"] == pytest.approx(2.0 / 54.0)
    assert ex.ridge_trough(rows, "outside", limit_m=0.9)["ratio"] == pytest.approx(1.0)


def test_ridge_trough_needs_both_tails() -> None:
    rows = [_row("brain_coral", -0.15, 0.0, 1.0, 5)]
    with pytest.raises(ValueError, match="no terrain"):
        ex.ridge_trough(rows, "brain_coral", limit_m=0.9)


def test_rounding_turns_nan_into_none() -> None:
    assert ex.rounded([[1.23456, float("nan")]], 2) == [[1.23, None]]


def test_latitude_limit_is_checked() -> None:
    with pytest.raises(ValueError, match="max-lat"):
        ex.check_max_lat(95.0)
    assert ex.check_max_lat(70.0) == 70.0


def test_quantile_curve_splits_bins_by_area() -> None:
    # Two bins of equal area, the higher one holding three times the rocks:
    # the lower half of the terrain is at 0.5 of the mean density, the upper half at 1.5.
    rows = [
        _row("brain_coral", -0.3, 0.0, 4.0, 100),
        _row("brain_coral", 0.0, 0.3, 4.0, 300),
    ]
    assert ex.quantile_curve(rows, "brain_coral", parts=2) == pytest.approx([0.5, 1.5])
    assert ex.quantile_curve(rows, "brain_coral", parts=4) == pytest.approx(
        [0.5, 0.5, 1.5, 1.5]
    )
    # One bin over all the terrain is flat whatever the number of parts.
    flat = [_row("outside", -3.0, 3.0, 7.0, 70)]
    assert ex.quantile_curve(flat, "outside", parts=10) == pytest.approx([1.0] * 10)
    with pytest.raises(ValueError, match="parts"):
        ex.quantile_curve(rows, "brain_coral", parts=1)
