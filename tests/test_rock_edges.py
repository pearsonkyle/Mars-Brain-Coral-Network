"""Tests for site/scripts/rock_edges.py against rock fields whose density on each side of an edge is known."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "site" / "scripts"))

import rock_edges as re_


def half_mask(rows: int = 40, cols: int = 40, edge: int = 20) -> np.ndarray:
    mask = np.zeros((rows, cols), dtype=bool)
    mask[:, :edge] = True
    return mask


def test_signed_distance_of_a_straight_edge() -> None:
    d = re_.signed_distance(half_mask(), cell_m=100.0)
    # Cell centres sit half a cell from the edge: positive inside, negative outside.
    assert d[5, 19] == pytest.approx(50.0)
    assert d[5, 20] == pytest.approx(-50.0)
    assert d[5, 10] == pytest.approx(950.0)
    assert d[5, 29] == pytest.approx(-950.0)


def test_signed_distance_refuses_a_mask_without_an_edge() -> None:
    with pytest.raises(ValueError, match="edge"):
        re_.signed_distance(np.ones((4, 4), dtype=bool), cell_m=100.0)


def test_cells_of_rock_positions() -> None:
    i, j = re_.cell_index(
        np.array([0.0, 999.9, 500.0]),
        np.array([0.0, 1999.9, 1000.0]),
        (1000, 2000),
        (10, 20),
    )
    assert i.tolist() == [0, 9, 5]
    assert j.tolist() == [0, 19, 10]
    with pytest.raises(ValueError, match="outside"):
        re_.cell_index(np.array([1000.5]), np.array([0.0]), (1000, 2000), (10, 20))


def test_valid_cells_drop_the_partly_imaged_ends_of_each_row() -> None:
    counts = np.zeros((3, 8), dtype=int)
    counts[0, 2:7] = 5
    counts[1, 1:4] = 5
    counts[1, 5] = 2  # a rock-free cell between imaged cells stays valid
    valid = re_.valid_cells(counts)
    assert valid[0].tolist() == [False, False, False, True, True, True, False, False]
    assert valid[1].tolist() == [False, False, True, True, True, False, False, False]
    assert not valid[2].any()


def test_profile_recovers_a_known_density_step() -> None:
    rng = np.random.default_rng(3)
    mask = half_mask()
    shape = (4000, 4000)  # image pixels: 100 px per mask cell
    n_out = 40000
    rows = rng.uniform(0, shape[0], 2 * n_out)
    cols = rng.uniform(0, shape[1], 2 * n_out)
    inside = cols < 2000
    keep = ~inside | (rng.uniform(size=rows.size) < 0.5)  # half the density inside
    rows, cols = rows[keep], cols[keep]
    diameter = np.where(cols < 2000, 1.0, 2.0)
    rel = np.where(
        rng.uniform(size=rows.size) < np.where(cols < 2000, 0.7, 0.5), 1.0, -1.0
    )
    p = re_.scene_profile(
        mask,
        shape,
        scale_m=1.0,
        rows=rows,
        cols=cols,
        diameter=diameter,
        rel_elev=rel,
        edges_m=np.array([-800.0, -400.0, 0.0, 400.0, 800.0]),
    )
    density = np.array(p["density_per_km2"])
    assert density[2:].mean() / density[:2].mean() == pytest.approx(0.5, rel=0.05)
    # True density outside: 80,000 rocks on 16 km2 of image, of which half are outside on 8 km2.
    assert density[0] == pytest.approx(5000.0, rel=0.05)
    assert p["median_diameter_m"] == [2.0, 2.0, 1.0, 1.0]
    assert p["share_on_highs"][3] == pytest.approx(0.7, abs=0.02)
    assert p["share_on_highs"][0] == pytest.approx(0.5, abs=0.02)
    assert p["relative_density"][0] == pytest.approx(1.0, rel=0.05)


def test_small_rocks_are_left_out() -> None:
    mask = half_mask(10, 10, 5)
    rng = np.random.default_rng(1)
    rows, cols = rng.uniform(0, 1000, 5000), rng.uniform(0, 1000, 5000)
    diameter = np.where(np.arange(5000) % 2 == 0, 0.5, 1.0)
    args = {
        "rows": rows,
        "cols": cols,
        "rel_elev": np.zeros(5000),
        "edges_m": np.array([-300.0, 0.0, 300.0]),
    }
    every = re_.scene_profile(
        mask, (1000, 1000), 1.0, diameter=diameter, min_diameter_m=0.0, **args
    )
    large = re_.scene_profile(
        mask, (1000, 1000), 1.0, diameter=diameter, min_diameter_m=0.75, **args
    )
    assert sum(large["rocks"]) == pytest.approx(sum(every["rocks"]) / 2, rel=0.05)


def test_summary_takes_the_median_scene() -> None:
    scenes = {
        "a": {
            "relative_density": [1.0, 0.4],
            "share_on_highs": [0.5, 0.6],
            "median_diameter_m": [1.0, 1.1],
        },
        "b": {
            "relative_density": [1.0, 0.6],
            "share_on_highs": [0.5, 0.7],
            "median_diameter_m": [1.0, 1.2],
        },
        "c": {
            "relative_density": [1.0, None],
            "share_on_highs": [0.5, None],
            "median_diameter_m": [1.0, None],
        },
    }
    s = re_.summarise(scenes)
    assert s["relative_density"]["median"] == [1.0, 0.5]
    assert s["relative_density"]["scenes"] == [3, 2]
    assert s["share_on_highs"]["median"][1] == pytest.approx(0.65)
