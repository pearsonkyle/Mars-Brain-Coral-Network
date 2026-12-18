"""brainterrain.omega: OMEGA global maps (Ody et al. 2012) sampled at sites and in rings around them."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from brainterrain import omega

LABEL = (Path(__file__).parent / "fixtures" / "omega_ferric_bd530_equ_map.lbl").read_text(encoding="latin-1")


def test_label_of_the_archive_map() -> None:
    lab = omega.parse_map_label(LABEL)
    assert (lab["LINES"], lab["LINE_SAMPLES"], lab["MAP_RESOLUTION"]) == (7200, 14400, 40.0)
    assert lab["SAMPLE_BITS"] == 16 and lab["MISSING_CONSTANT"] == -32768
    grid = omega.MapGrid(lab["LINES"], lab["LINE_SAMPLES"], lab["MAP_RESOLUTION"])
    # the label's own limits: 90 N at the top edge, 180 W at the left edge, pixel centres half a pixel in
    assert grid.pixel(90 - 0.0125, -180 + 0.0125) == (0, 0)
    assert grid.pixel(-90 + 0.0125, 180 - 0.0125) == (7199, 14399)
    assert grid.pixel(0.0125, 0.0125 + 360) == (3599, 7200)  # east longitudes of 0-360 wrap


def test_scaling_and_missing() -> None:
    lab = omega.parse_map_label(LABEL)
    raw = np.array([[-32768, 0, 1000]], dtype="<i2")
    v = omega.scale(raw, lab)
    assert np.isnan(v[0, 0])
    assert v[0, 1] == pytest.approx(lab["OFFSET"]) and v[0, 2] == pytest.approx(lab["OFFSET"] + 1000 * lab["SCALING_FACTOR"])


def test_disc_and_ring_read_a_planted_patch_and_wrap_in_longitude() -> None:
    grid = omega.MapGrid(180 * 4, 360 * 4, 4.0)
    lat, lon = grid.centres()
    world = np.full((grid.lines, grid.samples), 1.0)
    d = omega.angular_distance(lat[:, None], lon[None, :], 40.0, 179.5)
    world[d < 1.0] = 5.0  # a patch of 1 degree radius straddling the date line at 40 N
    assert omega.disc_median(world, grid, 40.0, 179.5, 0.8) == pytest.approx(5.0)
    assert omega.disc_median(world, grid, 40.0, -179.8, 0.5) == pytest.approx(5.0)  # the same patch from the other side
    assert omega.ring_median(world, grid, 40.0, 179.5, 2.0, 4.0) == pytest.approx(1.0)
    world[np.abs(lat) > 89, :] = np.nan
    assert np.isnan(omega.disc_median(world, grid, 89.9, 0.0, 0.05))
    with pytest.raises(ValueError):
        omega.ring_median(world, grid, 40.0, 0.0, 3.0, 2.0)
    with pytest.raises(ValueError):
        omega.disc_median(world, grid, 95.0, 0.0, 1.0)


def test_angular_distance_against_known_arcs() -> None:
    assert omega.angular_distance(0, 0, 0, 90) == pytest.approx(90.0)
    assert omega.angular_distance(90, 10, -90, 200) == pytest.approx(180.0)
    assert omega.angular_distance(40, 0, 40, 1) == pytest.approx(np.cos(np.radians(40)), rel=1e-3)  # short arc
    assert omega.nearest_distance([40.0], [10.0], [41.0, 0.0], [10.0, 10.0])[0] == pytest.approx(1.0)
