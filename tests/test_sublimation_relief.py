"""Tests for site/scripts/sublimation_relief.py against a numerical integration and exact limits."""

from __future__ import annotations

import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "site" / "scripts"))

import sublimation_relief as sr

MYR = 1e6 * 3.156e7


def test_lag_growth_matches_a_numerical_integration() -> None:
    # dx/dt = k / (L0 + c x), integrated by scipy, against L = sqrt(L0^2 + 2 c k t).
    l0, c, k = 0.3, 0.25, 2.0e-13
    out = solve_ivp(lambda t, x: k / (l0 + c * x), (0, 5 * MYR), [0.0], rtol=1e-10, atol=1e-12)
    consumed = out.y[0, -1]
    assert sr.lag_thickness(l0, c, k, 5 * MYR) == pytest.approx(l0 + c * consumed, rel=1e-6)
    assert sr.lowering(l0, c, k, 5 * MYR) == pytest.approx((1 - c) * consumed, rel=1e-6)


def test_clean_ice_under_a_fixed_lag_sinks_at_a_constant_rate() -> None:
    assert sr.lowering(0.5, 0.0, 1.0e-13, 1.0e13) == pytest.approx(1.0e-13 * 1.0e13 / 0.5)


def test_relief_grows_to_its_limit_and_no_further() -> None:
    thin, thick, c, k = 0.1, 0.6, 0.2, 2.0e-13
    limit = sr.relief_limit(thin, thick, c)
    assert limit == pytest.approx((1 - c) / c * (thick - thin))
    times = np.array([0.01, 0.1, 1, 10, 1000]) * MYR
    relief = [sr.relief(thin, thick, c, k, t) for t in times]
    assert all(b > a for a, b in pairwise(relief))
    assert relief[-1] == pytest.approx(limit, rel=0.02)
    assert relief[-1] < limit


def test_contrast_needed_inverts_the_limit() -> None:
    contrast = sr.lag_contrast_for(1.36, 0.3)
    assert sr.relief_limit(0.2, 0.2 + contrast, 0.3) == pytest.approx(1.36)


def test_time_to_a_share_of_the_limit() -> None:
    thin, thick, c, k = 0.1, 0.6, 0.2, 2.0e-13
    t = sr.time_to_share(thin, thick, c, k, 0.9)
    assert sr.relief(thin, thick, c, k, t) == pytest.approx(0.9 * sr.relief_limit(thin, thick, c), rel=1e-4)


def test_loss_coefficient_is_ficks_law() -> None:
    # D * (porosity / tortuosity) * vapour density difference / ice density.
    assert sr.loss_coefficient(3.0e-4, 0.4, 3.0, 5.0e-6, 920.0) == pytest.approx(3.0e-4 * 0.4 / 3.0 * 5.0e-6 / 920.0)


def test_lag_made_per_metre_of_dirty_ice() -> None:
    # 20% dust by volume settling at 40% porosity: 0.2 / 0.6 m of lag per metre consumed.
    assert sr.lag_per_metre(0.2, 0.4) == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="dust"):
        sr.lag_per_metre(0.7, 0.4)


def test_bad_input_is_refused() -> None:
    with pytest.raises(ValueError, match="lag"):
        sr.lag_thickness(0.0, 0.2, 1e-13, 1.0)
    with pytest.raises(ValueError, match="thicker"):
        sr.relief(0.5, 0.2, 0.2, 1e-13, 1.0)
    with pytest.raises(ValueError, match="share"):
        sr.time_to_share(0.1, 0.6, 0.2, 1e-13, 1.2)
