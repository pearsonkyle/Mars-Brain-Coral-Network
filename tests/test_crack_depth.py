"""Tests for site/scripts/crack_depth.py against closed forms of a Maxwell solid and of an edge crack."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "site" / "scripts"))

import crack_depth as cd

YEAR = 5.9355e7
OMEGA = 2 * math.pi / YEAR


def constant(creep: float, n: float = 1.0) -> cd.Rheology:
    """A solid with fixed stiffness and expansion and one creep law without temperature dependence."""
    return cd.Rheology(
        youngs=lambda t: np.full_like(t, 1.0e10),
        expansion=lambda t: np.full_like(t, 2.0e-5),
        poisson=0.4,
        regimes=((0.0, 1000.0, creep, n, 0.0),),
    )


def test_elastic_solid_holds_the_whole_cooling() -> None:
    # No creep: stress is E alpha (T_start - T) / (1 - nu); starting at the warmest, the peak is twice the amplitude.
    stress = cd.stress_history(np.array([200.0]), np.array([5.0]), np.array([0.0]), constant(0.0), years=2)
    assert stress.max() == pytest.approx(1.0e10 * 2.0e-5 * 10.0 / 0.6, rel=1e-3)
    assert stress.min() == pytest.approx(0.0, abs=1e3)


def test_linear_maxwell_solid_matches_its_closed_form() -> None:
    # d(sigma)/dt = -M (alpha dT/dt + c sigma / 2): a sinusoid of amplitude M alpha A w tau / sqrt(1 + (w tau)^2).
    modulus = 1.0e10 / 0.6
    for tau_years in (0.05, 0.3, 3.0):
        tau = tau_years * YEAR
        creep = 2.0 / (modulus * tau)
        stress = cd.stress_history(np.array([200.0]), np.array([5.0]), np.array([0.0]), constant(creep), years=30)
        last = stress[:, -cd.STEPS_PER_YEAR:]
        expected = modulus * 2.0e-5 * 5.0 * OMEGA * tau / math.sqrt(1 + (OMEGA * tau) ** 2)
        assert last.max() == pytest.approx(expected, rel=0.01)
        assert last.min() == pytest.approx(-expected, rel=0.01)


def test_depths_are_independent_and_lag() -> None:
    # The same wave at two depths, one a quarter year late: the same stress, a quarter year late.
    stress = cd.stress_history(np.array([200.0, 200.0]), np.array([5.0, 5.0]), np.array([0.0, math.pi / 2]), constant(1e-18), years=12)
    quarter = cd.STEPS_PER_YEAR // 4
    a = stress[0, -2 * cd.STEPS_PER_YEAR : -cd.STEPS_PER_YEAR]
    b = stress[1, -2 * cd.STEPS_PER_YEAR + quarter : -cd.STEPS_PER_YEAR + quarter]
    assert np.allclose(a, b, atol=0.01 * np.abs(a).max())


def test_icy_soil_rheology_is_mellons_tables() -> None:
    r = cd.icy_soil()
    t = np.array([200.0])
    assert r.youngs(t)[0] == pytest.approx(2.339e10 - 6.48e7 * 200)
    assert r.expansion(t)[0] == pytest.approx(1.11e-7 * 200 - 1.42e-6)
    # Regime B at 210 K and 1 MPa: 10^-18.9 * (1e6)^4 * exp(-61e3 / (R 210)).
    rate = cd.creep_rate(np.array([1.0e6]), np.array([210.0]), r)[0]
    assert rate == pytest.approx(10**-18.9 * 1e24 * math.exp(-61e3 / (8.314462 * 210)) / 2, rel=1e-6)
    # Compression creeps the other way.
    assert cd.creep_rate(np.array([-1.0e6]), np.array([210.0]), r)[0] == pytest.approx(-rate)


def test_tensile_zone_is_the_deepest_stress_above_strength() -> None:
    z = np.linspace(0, 10, 1001)
    assert cd.tensile_zone(z, 4.0e6 * np.exp(-z / 2.0), 2.0e6) == pytest.approx(2.0 * math.log(2.0), abs=0.02)
    assert cd.tensile_zone(z, np.full_like(z, 1.0e6), 2.0e6) == 0.0


def test_bad_input_is_refused() -> None:
    with pytest.raises(ValueError, match="amplitude"):
        cd.stress_history(np.array([200.0]), np.array([-1.0]), np.array([0.0]), constant(0.0))
    with pytest.raises(ValueError, match="temperature"):
        cd.stress_history(np.array([20.0]), np.array([30.0]), np.array([0.0]), constant(0.0))
    with pytest.raises(ValueError, match="same shape"):
        cd.stress_history(np.array([200.0, 210.0]), np.array([1.0]), np.array([0.0]), constant(0.0))
