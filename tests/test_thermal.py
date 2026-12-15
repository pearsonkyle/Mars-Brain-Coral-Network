"""Tests for climate.thermal."""
import numpy as np
import pytest

from climate.orbit import Orbit
from climate.thermal import Column, make_grid, run_model, solve_tridiagonal


def test_solve_tridiagonal_matches_dense() -> None:
    rng = np.random.default_rng(0)
    n, m = 6, 3
    a = rng.uniform(-1, 0, (n, m))
    c = rng.uniform(-1, 0, (n, m))
    b = 3 + rng.uniform(0, 1, (n, m))
    d = rng.uniform(0, 1, (n, m))
    x = solve_tridiagonal(a, b, c, d)
    for j in range(m):
        mat = np.diag(b[:, j]) + np.diag(a[1:, j], -1) + np.diag(c[:-1, j], 1)
        np.testing.assert_allclose(mat @ x[:, j], d[:, j], rtol=1e-10)


def test_grid_is_increasing() -> None:
    z = make_grid(n=30, z_top=0.002, z_bottom=10.0)
    assert z[0] == pytest.approx(0.002)
    assert z[-1] == pytest.approx(10.0, rel=1e-6)
    assert np.all(np.diff(z) > 0)


def test_equator_temperatures_are_martian() -> None:
    orb = Orbit(obliquity=25.19, eccentricity=0.0934, ls_perihelion=251.0)
    col = Column(latitude_deg=np.array([0.0]), albedo=0.25, thermal_inertia=250.0)
    res = run_model(orb, col, years=2, steps_per_sol=48)
    ts = res.surface_max
    assert 270 < ts[0] < 310  # equatorial daytime maxima
    assert 150 < res.surface_min[0] < 200
    assert 200 < res.surface_mean[0] < 230


def test_polar_night_holds_co2_frost_temperature() -> None:
    orb = Orbit(obliquity=25.19, eccentricity=0.0934, ls_perihelion=251.0)
    col = Column(latitude_deg=np.array([80.0]), albedo=0.25, thermal_inertia=250.0)
    res = run_model(orb, col, years=2, steps_per_sol=24)
    assert res.surface_min[0] == pytest.approx(col.t_co2, abs=1.0)


def test_per_column_surface_properties() -> None:
    orb = Orbit(obliquity=25.19, eccentricity=0.0934, ls_perihelion=251.0)
    col = Column(latitude_deg=np.array([0.0, 0.0]), albedo=np.array([0.28, 0.18]),
                 thermal_inertia=np.array([100.0, 400.0]))
    res = run_model(orb, col, years=1, steps_per_sol=24)
    # dusty, low-inertia ground swings more over a sol than rocky ground
    assert res.surface_max[0] - res.surface_min[0] > res.surface_max[1] - res.surface_min[1]


def test_column_rejects_bad_inertia() -> None:
    with pytest.raises(ValueError):
        Column(latitude_deg=np.array([0.0, 10.0]), thermal_inertia=np.array([100.0, -1.0]))
    with pytest.raises(ValueError):
        Column(latitude_deg=np.array([0.0, 10.0]), thermal_inertia=np.array([100.0, 200.0, 300.0]))
