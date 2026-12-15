"""Tests for climate.rocks."""
import numpy as np
import pytest

from climate.rocks import density_per_km2, ridge_fraction_by_size, size_relief_slope


def test_ridge_fraction_by_size() -> None:
    d = np.array([2.0, 2.0, 3.0, 3.0, 5.0, 5.0])
    rel = np.array([0.5, -0.5, 0.2, 0.3, -0.1, 0.4])
    edges = np.array([1.5, 2.5, 4.0, 6.0])
    frac, n = ridge_fraction_by_size(d, rel, edges)
    np.testing.assert_allclose(frac, [0.5, 1.0, 0.5])
    np.testing.assert_array_equal(n, [2, 2, 2])


def test_density_per_km2() -> None:
    assert density_per_km2(500, 2.0e6) == pytest.approx(250.0)
    with pytest.raises(ValueError):
        density_per_km2(10, 0.0)


def test_size_relief_slope_recovers_trend() -> None:
    rng = np.random.default_rng(1)
    d = rng.uniform(1.5, 6, 5000)
    rel = 0.1 * d + rng.normal(0, 0.05, d.size)
    slope, err = size_relief_slope(d, rel)
    assert slope == pytest.approx(0.1, abs=0.01)
    assert err > 0
