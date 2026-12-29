"""Tests for story/make_thermal_checks.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "story"))

import make_thermal_checks as mtc


def _row(
    name: str, lat: float, lon: float, vetting: str, diff: float, other: float
) -> dict[str, str]:
    return {
        "name": name,
        "lat": str(lat),
        "lon": str(lon),
        "vetting": vetting,
        "difference": str(diff),
        "ti_other": str(other),
    }


def test_contrast_points_groups_and_relative_values() -> None:
    vetted = [
        _row("A", 40, 350, "yes", -10, 200),
        _row("B", -40, 10, "no", 4, 200),
        _row("C", 40, 10, "x", 1, 1),
    ]
    cand = [
        _row("A", 40, 350, "candidate", -99, 100),
        _row("D", -42, 20, "candidate", -6, 300),
        _row("E", 41, 20, "candidate", float("nan"), 200),
        _row("F", 41, 20, "candidate", 5, 0),
    ]
    p = mtc.contrast_points(vetted, cand, {"D": "strong"})
    assert p["id"] == [
        "A",
        "B",
        "D",
    ]  # A kept once (vetted), C unknown vetting, E NaN, F no inertia outside
    assert p["group"] == ["confirmed", "rejected", "candidate strong"]
    assert p["rel"] == [pytest.approx(-0.05), pytest.approx(0.02), pytest.approx(-0.02)]
    assert p["lon"][0] == pytest.approx(-10)


def test_contrast_points_rejects_bad_latitude() -> None:
    with pytest.raises(ValueError):
        mtc.contrast_points([_row("A", 95, 0, "yes", -1, 100)], [], {})


def test_summarize_groups_by_hemisphere() -> None:
    p = {
        "group": ["g", "g", "g", "g"],
        "rel": [-0.1, 0.1, -0.2, -0.04],
        "lat": [40, 41, 42, -40],
    }
    s = {(r["group"], r["hemisphere"]): r for r in mtc.summarize_groups(p)}
    assert s[("g", "north")]["n"] == 3 and s[("g", "north")][
        "median_rel"
    ] == pytest.approx(-0.1)
    assert s[("g", "north")]["share_lower"] == pytest.approx(2 / 3, abs=1e-3)
    assert s[("g", "south")]["median_rel"] == pytest.approx(-0.04)


def test_finite_replaces_nan_for_json() -> None:
    assert mtc._finite({"a": [1.0, float("nan")], "b": float("inf"), "c": "x"}) == {
        "a": [1.0, None],
        "b": None,
        "c": "x",
    }


def test_contrast_by_latitude_bins_and_trend() -> None:
    lat = [26, 27, 28, 29, 30, 41, 42, 43, 44, 45] + [-41, -42, -43, -44, -45]
    rel = [-0.10, -0.09, -0.11, -0.10, -0.12, 0.0, 0.01, -0.01, 0.0, 0.02] + [-0.05] * 5
    lon = [10.0 * k for k in range(15)]
    p = {"lat": lat, "lon": lon, "rel": rel, "group": ["candidate strong"] * 15}
    out = {
        (r["hemisphere"], r["group"]): r
        for r in mtc.contrast_by_latitude(p, width=5, min_n=3)
    }
    n = out[("north", "candidate strong")]
    assert [b["lat0"] for b in n["bins"]] == [25, 40]  # 30 and 45 hold one image each
    assert n["bins"][0]["median_rel"] == pytest.approx(-0.10)
    assert n["spearman"] > 0.7 and n["p"] < 0.05
    assert out[("south", "candidate strong")]["bins"] == [
        {"lat0": 40, "n": 4, "median_rel": -0.05}
    ]


def test_contrast_by_latitude_joins_repeat_images() -> None:
    # Ten images of one slope and four single images: the slope counts once.
    lat = [-29.8] * 10 + [-41.0, -42.0, -43.0, -44.0]
    lon = [29.1] * 10 + [10.0, 20.0, 30.0, 40.0]
    rel = [-0.3] * 10 + [-0.02] * 4
    p = {"lat": lat, "lon": lon, "rel": rel, "group": ["candidate weak"] * 14}
    r = mtc.contrast_by_latitude(p, width=5, min_n=1)
    south = next(x for x in r if x["group"] == "candidates (all)")
    assert south["n_locations"] == 5
    assert south["bins"][0] == {"lat0": 25, "n": 1, "median_rel": -0.3}


def _grid() -> dict:
    """A plane in latitude and elevation (bilinear interpolation is exact on it), unstable above 2 km."""
    np = pytest.importorskip("numpy")
    lat = np.arange(-89.0, 90.0, 1.0)
    elev = np.arange(-8000.0, 12001.0, 1000.0)
    z = 2.0 - 0.02 * np.abs(lat)[None, :] + 1e-4 * elev[:, None]
    z = np.where(elev[:, None] > 2000, np.nan, z)
    return {"lat": lat, "elevation": elev, "z": z}


def test_ice_depth_at_matches_plane_and_unstable() -> None:
    g = _grid()
    assert mtc.ice_depth_at(40.3, -2500.0, g) == pytest.approx(2.0 - 0.02 * 40.3 - 0.25)
    assert mtc.ice_depth_at(-45.5, 0.0, g) == pytest.approx(2.0 - 0.02 * 45.5)
    assert mtc.ice_depth_at(40.0, 5000.0, g) is None  # no stable ice
    with pytest.raises(ValueError):
        mtc.ice_depth_at(95.0, 0.0, g)


def _places(rows: list[tuple[float, float, float]]) -> dict:
    return {
        "lat": [r[0] for r in rows],
        "lon": [r[1] for r in rows],
        "rel": [r[2] for r in rows],
        "group": ["candidate strong"] * len(rows),
    }


def test_contrast_vs_ice_depth_finds_depth_beyond_latitude() -> None:
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(1)
    rows, depth = [], {}
    for k in range(120):
        lat = 35 + 15 * rng.random()
        lon = k * 2.0
        d = 0.2 + 1.5 * rng.random()  # depth varies independently of latitude
        depth[(round(lat, 4), round(lon, 4))] = d
        rows.append((lat, lon, -0.1 * (2.0 - d) + 0.01 * rng.normal()))
    rows.append((rows[0][0], rows[0][1] + 0.01, rows[0][2]))  # repeat image, same place
    res = mtc.contrast_vs_ice_depth(
        _places(rows),
        lambda la, lo: depth.get(
            (round(la, 4), round(lo, 4)),
            depth[min(depth, key=lambda k: abs(k[0] - la) + abs(k[1] - lo))],
        ),
        n_perm=500,
    )
    north = next(
        r
        for r in res
        if r["group"] == "candidate strong" and r["hemisphere"] == "north"
    )
    assert north["n_locations"] == 120
    assert north["spearman"] > 0.8 and north["p_within_latitude"] < 0.01
    assert sum(b["n"] for b in north["bins"]) == 120


def test_contrast_vs_ice_depth_latitude_alone_is_not_depth() -> None:
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(2)
    rows = [(35 + 15 * rng.random(), k * 2.0, 0.0) for k in range(150)]
    rows = [
        (la, lo, -0.05 * (50 - la) / 15 + 0.01 * rng.normal()) for la, lo, _ in rows
    ]
    # depth follows latitude only: the overall rank correlation is strong, within latitude bins it is noise
    res = mtc.contrast_vs_ice_depth(
        _places(rows), lambda la, lo: 2.0 - 0.03 * la + 0.05 * rng.normal(), n_perm=500
    )
    north = next(
        r
        for r in res
        if r["group"] == "candidate strong" and r["hemisphere"] == "north"
    )
    assert abs(north["spearman"]) > 0.5
    assert north["p_within_latitude"] > 0.01


def test_contrast_vs_ice_depth_counts_unstable_as_deepest() -> None:
    rows = [(40 + 0.5 * k, k * 3.0, -0.05 + 0.01 * k) for k in range(12)]
    res = mtc.contrast_vs_ice_depth(
        _places(rows), lambda la, lo: None if la > 44 else 0.3, n_perm=100
    )
    north = next(
        r
        for r in res
        if r["group"] == "candidate strong" and r["hemisphere"] == "north"
    )
    labels = {b["depth"]: b["n"] for b in north["bins"]}
    assert labels["no stable ice"] == 3 and labels["0.25–0.5 m"] == 9


def test_contrast_vs_ice_depth_no_ice_anywhere_gives_no_statistic() -> None:
    rows = [(40 + 0.5 * k, k * 3.0, -0.05 + 0.01 * k) for k in range(12)]
    res = mtc.contrast_vs_ice_depth(_places(rows), lambda la, lo: None, n_perm=50)
    north = res[0]
    assert north["spearman"] is None and north["p"] is None
    assert north["bins"] == [
        {"depth": "no stable ice", "n": 12, "median_rel": pytest.approx(0.005)}
    ]
