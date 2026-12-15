"""Tests for climate.history (Laskar orbital history and time weighting)."""
from pathlib import Path

import numpy as np
import pytest

from climate.history import (
    OrbitalHistory,
    field_at,
    load_laskar,
    mars_years_per_step,
    perihelion_weight,
    time_fraction,
)

SAMPLE = """\
         0.000   0.9331510138445080D-01   0.4396382633078325D+00   0.1239967959714032D+01
        -1.000   0.9241356725821658D-01   0.4375542117706250D+00   0.1126532552566294D+01
        -2.000   0.9157146565648448D-01   0.4355410259278015D+00   0.1012909700550347D+01
"""


def test_load_laskar_parses_fortran_exponents(tmp_path: Path) -> None:
    f = tmp_path / "INSOLN.ASC"
    f.write_text(SAMPLE)
    h = load_laskar(f)
    assert isinstance(h, OrbitalHistory)
    np.testing.assert_allclose(h.time_kyr, [0.0, -1.0, -2.0])
    assert h.obliquity[0] == pytest.approx(25.19, abs=0.01)
    # Today's perihelion falls at Ls 251 (southern summer).
    assert h.ls_perihelion[0] == pytest.approx(251.04, abs=0.05)
    assert h.eccentricity[0] == pytest.approx(0.0933, abs=1e-4)


def test_load_laskar_rejects_bad_rows(tmp_path: Path) -> None:
    f = tmp_path / "bad.ASC"
    f.write_text("0.0 0.1 0.4\n")
    with pytest.raises(ValueError):
        load_laskar(f)


def test_perihelion_weight_limits() -> None:
    # 1 means the northern-summer-perihelion case (Ls 71), 0 the southern one (Ls 251).
    assert perihelion_weight(71.0, 0.0934) == pytest.approx(1.0)
    assert perihelion_weight(251.0, 0.0934) == pytest.approx(0.0)
    assert perihelion_weight(161.0, 0.0934) == pytest.approx(0.5)
    # A circular orbit has no perihelion season, so both cases count equally.
    assert perihelion_weight(71.0, 0.0) == pytest.approx(0.5)
    # Weights stay within [0, 1] when eccentricity exceeds the model's reference value.
    assert 0.0 <= perihelion_weight(np.array([71.0, 251.0]), 0.12).min()
    assert perihelion_weight(np.array([71.0]), 0.12).max() <= 1.0


def test_field_at_interpolates_obliquity_and_blends_perihelion() -> None:
    obl_axis = np.array([20.0, 30.0])
    grid = np.zeros((2, 2, 3))  # (perihelion [251, 71], obliquity, lat)
    grid[0] = [[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]]
    grid[1] = [[2.0, 2.0, 2.0], [12.0, 12.0, 12.0]]
    out = field_at(grid, obl_axis, obliquity=25.0, weight_north=0.5)
    np.testing.assert_allclose(out, [6.0, 6.0, 6.0])
    # Obliquity outside the grid is clamped to the nearest edge.
    np.testing.assert_allclose(field_at(grid, obl_axis, 50.0, 0.0), [10.0, 10.0, 10.0])


def test_time_fraction_and_years() -> None:
    mask = np.array([[True, False], [True, True], [False, False], [True, False]])
    np.testing.assert_allclose(time_fraction(mask), [0.75, 0.25])
    assert mars_years_per_step(1.0) == pytest.approx(531.7, abs=0.5)


def test_encode_state_packs_ice_and_cycles() -> None:
    from climate.history import decode_state, encode_state

    z = np.array([0.5, 0.5, 2.0, np.nan, 0.1])
    cycles = np.array([0.0, 12.4, 30.0, 5.0, 900.0])
    codes = encode_state(z, cycles)
    # 0: no ice within 1 m; 1: shallow ice that stays below 250 K; 2 + n: shallow ice with n cycles a year.
    np.testing.assert_array_equal(codes, [1, 14, 0, 0, 255])
    ice, cyc = decode_state(codes)
    np.testing.assert_array_equal(ice, [True, True, False, False, True])
    np.testing.assert_array_equal(cyc, [0, 12, 0, 0, 253])


def test_follow_history_shapes_and_today() -> None:
    from climate.history import follow_history

    h = OrbitalHistory(time_kyr=np.array([-1.0, 0.0]), eccentricity=np.array([0.0934, 0.0934]),
                       obliquity=np.array([20.0, 30.0]), ls_perihelion=np.array([251.0, 71.0]))
    obl = np.array([20.0, 30.0])
    z_grid = np.stack([np.full((2, 3), 0.5), np.full((2, 3), 0.1)])
    c_grid = np.stack([np.zeros((2, 3)), np.full((2, 3), 7.0)])
    z, c = follow_history(h, obl, z_grid, c_grid)
    assert z.shape == c.shape == (2, 3)
    np.testing.assert_allclose(z[0], 0.5)
    np.testing.assert_allclose(c[1], 7.0)
