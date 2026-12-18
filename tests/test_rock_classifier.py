"""Tests for site/scripts/rock_classifier.py against rock fields built with known answers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "site" / "scripts"))

import rock_classifier as rc


def field(seed: int = 5, n: int = 120000) -> dict[str, np.ndarray]:
    """Rocks on a 4000 px image whose left half is brain coral, half as dense there."""
    rng = np.random.default_rng(seed)
    rows, cols = rng.uniform(0, 4000, n), rng.uniform(0, 4000, n)
    inside = cols < 2000
    keep = ~inside | (rng.uniform(size=n) < 0.5)
    rows, cols, inside = rows[keep], cols[keep], inside[keep]
    m = rows.size
    diameter = rng.choice([0.9, 1.1, 1.7], size=m)
    # Inside, rocks of 1.7 m are removed once more, so their ratio is 0.25.
    drop = inside & (diameter == 1.7) & (rng.uniform(size=m) < 0.5)
    # Outside, half the rocks score low: a cut on the score then doubles the ratio.
    score = np.where(~inside & (rng.uniform(size=m) < 0.5), 0.6, 0.95)
    height = diameter * np.where(inside, 0.8, 1.0)
    rel = np.where(rng.uniform(size=m) < np.where(inside, 0.6, 0.5), 1.0, -1.0)
    out = {"rows": rows, "cols": cols, "diameter": diameter, "score": score, "height": height, "rel_elev": rel}
    return {k: v[~drop] for k, v in out.items()}


def mask() -> np.ndarray:
    grid = np.zeros((40, 40), dtype=bool)
    grid[:, :20] = True
    return grid


def test_scene_table_recovers_what_was_built_in() -> None:
    t = rc.scene_table(mask(), (4000, 4000), 1.0, **field(), size_edges=[0.75, 1.0, 1.5, 3.0], score_cuts=[0.0, 0.9])
    assert t["ratio_by_size"] == pytest.approx([0.5, 0.5, 0.25], rel=0.06)
    assert t["ratio_by_min_score"][1] / t["ratio_by_min_score"][0] == pytest.approx(2.0, rel=0.05)
    assert t["median_score"] == {"inside": pytest.approx(0.95), "outside": pytest.approx(0.6, abs=0.36)}
    assert t["low_score_share"]["inside"] == 0.0
    assert t["height_over_diameter"]["inside"] == pytest.approx(0.8)
    assert t["height_over_diameter"]["outside"] == pytest.approx(1.0)
    assert t["highs_by_size"]["inside"] == pytest.approx([0.6, 0.6, 0.6], abs=0.02)
    assert t["highs_by_size"]["outside"] == pytest.approx([0.5, 0.5, 0.5], abs=0.02)
    assert t["highs_gain"] == pytest.approx(0.1, abs=0.02)


def test_rocks_beside_the_edge_are_left_out() -> None:
    f = field()
    t = rc.scene_table(mask(), (4000, 4000), 1.0, **f, size_edges=[0.75, 3.0], score_cuts=[0.0])
    # 20 columns a side, less the column at the edge and the two image-edge columns of valid_cells' rule.
    assert t["area_km2"]["inside"] == pytest.approx(18 * 40 * 0.01, rel=0.06)
    assert t["rocks"]["inside"] + t["rocks"]["outside"] < f["rows"].size


def test_inputs_are_checked() -> None:
    f = field(n=2000)
    with pytest.raises(ValueError, match="rising"):
        rc.scene_table(mask(), (4000, 4000), 1.0, **f, size_edges=[1.0, 0.75], score_cuts=[0.0])
    with pytest.raises(ValueError, match="between 0 and 1"):
        rc.scene_table(mask(), (4000, 4000), 1.0, **f, size_edges=[0.75, 3.0], score_cuts=[1.5])


def test_spearman_against_known_values() -> None:
    assert rc.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert rc.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    # scipy.stats.spearmanr([1,2,3,4,5],[5,6,7,8,7]) = 0.8208
    assert rc.spearman([1, 2, 3, 4, 5], [5, 6, 7, 8, 7]) == pytest.approx(0.8208, abs=1e-4)
    with pytest.raises(ValueError, match="three"):
        rc.spearman([1, 2], [1, 2])


def test_summary_medians_and_counts() -> None:
    one = {
        "ratio_by_size": [0.5, 0.4], "ratio_by_min_score": [0.5, 0.6], "ratio": 0.5, "highs_gain": 0.1,
        "median_score": {"inside": 0.9, "outside": 0.95}, "height_over_diameter": {"inside": 1.0, "outside": 0.9},
        "highs_by_size": {"inside": [0.6, 0.55], "outside": [0.5, 0.5]},
    }
    two = {**one, "ratio_by_size": [0.7, 0.8], "ratio": 0.9, "highs_gain": 0.3, "height_over_diameter": {"inside": 0.8, "outside": 0.9}}
    three = {**one, "ratio": 0.7, "highs_gain": 0.2}
    s = rc.summarise({"a": one, "b": two, "c": three})
    assert s["ratio_by_size"]["median"] == [0.5, 0.4]
    assert s["scenes_larger_rocks_rarer"] == 2
    assert s["scenes_taller_inside"] == 2
    assert s["scenes_higher_score_inside"] == 0
    assert s["ratio_against_highs_gain_spearman"] == pytest.approx(1.0)


def test_size_spectrum_counts_rocks_per_area() -> None:
    f = field()
    t = rc.scene_table(mask(), (4000, 4000), 1.0, **f, size_edges=[0.75, 1.0, 1.5, 3.0], score_cuts=[0.0], spectrum_edges=[0.8, 1.0, 1.2, 1.8])
    out, ins = t["spectrum"]["outside"], t["spectrum"]["inside"]
    # Three sizes in equal numbers outside; 60,000 rocks on the 8 km2 outside: 2,500 per km2 per size.
    assert out == pytest.approx([2500.0, 2500.0, 2500.0], rel=0.06)
    assert ins == pytest.approx([1250.0, 1250.0, 625.0], rel=0.08)


def test_pooled_spectrum_weights_scenes_by_area() -> None:
    a = {"spectrum": {"inside": [10.0], "outside": [100.0]}, "area_km2": {"inside": 1.0, "outside": 1.0}}
    b = {"spectrum": {"inside": [40.0], "outside": [400.0]}, "area_km2": {"inside": 3.0, "outside": 1.0}}
    pooled = rc.pooled_spectrum([a, b])
    assert pooled["inside"] == [pytest.approx(32.5)]
    assert pooled["outside"] == [pytest.approx(250.0)]


def test_recovery_ratio_and_correction() -> None:
    recovery = {"brain_coral": {"1.0": 0.2, "2.0": 0.1, "3.0": 0.05}, "outside": {"1.0": 0.4, "2.0": 0.4, "3.0": 0.2}}
    sizes, ratio = rc.recovery_ratio(recovery)
    assert sizes == [1.0, 2.0, 3.0]
    assert ratio == pytest.approx([0.5, 0.25, 0.25])
    # A measured ratio of 0.3 where the detector finds half as many planted rocks inside is a true ratio of 0.6.
    corrected = rc.correct_for_recovery([0.3, 0.3, None], [0.75, 1.25, 1.75, 2.25], sizes, ratio)
    assert corrected[0] == pytest.approx(0.6)  # bin centre 1.0
    assert corrected[1] == pytest.approx(0.3 / 0.375)  # bin centre 1.5: halfway between 0.5 and 0.25
    assert corrected[2] is None
    with pytest.raises(ValueError, match="outside"):
        rc.recovery_ratio({"brain_coral": {"1.0": 0.2}, "outside": {"1.0": 0.0}})
