"""Tests for story/make_label_set.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "story"))

import make_label_set as mls


def _points(rows: list[tuple[str, float, float, str]]) -> dict:
    return {
        "id": [r[0] for r in rows],
        "lat": [r[1] for r in rows],
        "lon": [r[2] for r in rows],
        "group": [r[3] for r in rows],
        "rel": [0.0] * len(rows),
    }


def _many() -> list[tuple[str, float, float, str]]:
    rows = []
    k = 0
    for lat in (-27.0, -32.0, -37.0, -42.0, -47.0, -52.0):
        for j in range(12):
            for strength in ("strong", "weak"):
                rows.append(
                    (
                        f"ESP_{k:06d}_1300",
                        lat + 0.3 * (j % 3),
                        5.0 * j + (strength == "weak"),
                        f"candidate {strength}",
                    )
                )
                k += 1
    return rows


def test_one_image_per_place_south_only_and_balanced() -> None:
    rows = _many() + [
        ("ESP_999999_2200", 40.0, 0.0, "candidate strong"),
        ("PSP_000001_1300", -40.0, 0.0, "confirmed"),
    ]
    s = mls.south_thermal_set(_points(rows), {r[0] for r in rows}, n_per=4, seed=1)
    ids = [x["id"] for x in s["items"]]
    assert len(ids) == len(set(ids)) == 32
    assert "ESP_999999_2200" not in ids and "PSP_000001_1300" not in ids
    places = {(round(r[1] / 0.1), round(r[2] / 0.1)) for r in rows if r[0] in ids}
    assert len(places) == 32
    strata = [x["stratum"] for x in s["items"]]
    assert all(strata.count(t) == 4 for t in set(strata)) and len(set(strata)) == 8
    # strata take turns, so stopping early still covers every band
    assert len(set(strata[:8])) == 8


def test_most_imaged_place_is_always_in() -> None:
    rows = _many() + [
        (f"ESP_77{k:04d}_1500", -29.8, 100.0, "candidate weak") for k in range(16)
    ]
    s = mls.south_thermal_set(_points(rows), {r[0] for r in rows}, n_per=4, seed=3)
    picked = [x for x in s["items"] if x["id"].startswith("ESP_77")]
    assert len(picked) == 1 and picked[0]["stratum"] == "most imaged place"


def test_same_seed_same_set_and_unknown_ids_dropped() -> None:
    rows = _many()
    known = {r[0] for r in rows[:-10]}
    a = mls.south_thermal_set(_points(rows), known, n_per=4, seed=5)
    b = mls.south_thermal_set(_points(rows), known, n_per=4, seed=5)
    assert a == b and all(x["id"] in known for x in a["items"])
    with pytest.raises(ValueError):
        mls.south_thermal_set(_points(rows), known, n_per=0, seed=5)
