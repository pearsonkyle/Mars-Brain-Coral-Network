"""Tests for brainterrain.design: the sample design shared by the texture, brightness and temperature comparisons."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))
from brainterrain.design import (
    SLOPE_EDGES,
    across_sites,
    core_tiles,
    in_global_dust_storm,
    mars_year,
    matched_difference,
    matched_ratio,
    sign_test,
    strata,
)


def test_strata_split_slope_then_facing_and_ignore_facing_on_flat_ground() -> None:
    # downhill is measured from east toward south: 270 faces north, 0 east, 90 south, 180 west
    slope = np.array([1.0, 1.0, 3.0, 3.0, 3.0, 3.0, 7.0, 15.0, 30.0])
    down = np.array([0.0, 180.0, 270.0, 0.0, 90.0, 180.0, 270.0, 270.0, 270.0])
    s = strata(slope, down)
    assert s[0] == s[1]  # flat: one stratum whatever the facing
    assert len({s[2], s[3], s[4], s[5]}) == 4  # the four facings at one slope
    assert len({s[2], s[6], s[7], s[8]}) == 4  # the slope bins above flat
    assert s[2] // 10 == 1 and s[2] % 10 == 0  # slope bin 1, north
    assert len(SLOPE_EDGES) == 6
    with pytest.raises(ValueError):
        strata(np.array([-1.0]), np.array([0.0]))
    with pytest.raises(ValueError):
        strata(slope, down[:3])


def test_strata_facing_boundaries_are_45_degrees_either_side() -> None:
    slope = np.full(4, 4.0)
    # azimuth = downhill + 90: 44 and 316 degrees azimuth are north, 46 east
    s = strata(slope, np.array([44.0 - 90.0, 316.0 - 90.0, 46.0 - 90.0, 0.0]))
    assert s[0] == s[1] and s[2] == s[3] and s[0] != s[2]


def test_core_tiles_need_all_eight_neighbours_in_the_same_region() -> None:
    rows, cols = np.mgrid[0:5, 0:6]
    region = np.where(cols < 3, "inside", "outside")
    core = core_tiles(rows.ravel(), cols.ravel(), region.ravel()).reshape(5, 6)
    assert core[1:4, 1].all() and core[1:4, 4].all()
    assert not core[:, 2].any() and not core[:, 3].any()  # the boundary columns
    assert (
        not core[0].any() and not core[:, 0].any()
    )  # the grid edge has missing neighbours
    assert core.sum() == 6
    with pytest.raises(ValueError):
        core_tiles(rows.ravel(), cols.ravel()[:3], region.ravel())


def test_matched_difference_removes_a_strata_effect() -> None:
    rng = np.random.default_rng(1)
    n = 4000
    stratum = rng.integers(0, 4, n)
    target = rng.random(n) < np.where(stratum >= 2, 0.8, 0.2)
    values = 200.0 + 5.0 * stratum - 1.5 * target + rng.normal(0.0, 0.3, n)
    d = matched_difference(values, target, stratum)
    assert d.difference == pytest.approx(-1.5, abs=0.1)
    assert d.n_strata == 4
    assert (
        values[target].mean() - values[~target].mean() > 0
    )  # the plain difference has the wrong sign


def test_matched_difference_skips_thin_strata_and_nans() -> None:
    values = np.array([1.0, 2.0, np.nan, 5.0, 6.0, 7.0, 8.0])
    target = np.array([True, False, True, True, True, False, False])
    stratum = np.array([0, 0, 0, 1, 1, 1, 1])
    d = matched_difference(values, target, stratum, min_n=2)
    assert d.n_strata == 1 and d.difference == pytest.approx(5.5 - 7.5)
    empty = matched_difference(values, target, stratum, min_n=5)
    assert empty.n_strata == 0 and math.isnan(empty.difference)
    with pytest.raises(ValueError):
        matched_difference(values[:3], target, stratum)


def test_matched_ratio_is_the_matched_difference_of_logs() -> None:
    rng = np.random.default_rng(2)
    n = 3000
    stratum = rng.integers(0, 3, n)
    target = rng.random(n) < 0.4
    values = (
        np.exp(rng.normal(0.0, 0.2, n)) * (1.0 + stratum) * np.where(target, 1.5, 1.0)
    )
    r = matched_ratio(values, target, stratum)
    assert r.difference == pytest.approx(1.5, rel=0.05)
    values[0] = -1.0  # not positive: left out, as a NaN is
    assert matched_ratio(values, target, stratum).difference == pytest.approx(
        1.5, rel=0.05
    )


def test_sign_test_matches_binomial_tails() -> None:
    assert sign_test(1, 10) == pytest.approx(22 / 1024)
    assert sign_test(9, 10) == pytest.approx(22 / 1024)
    assert sign_test(5, 10) == 1.0
    assert sign_test(0, 0) == 1.0
    with pytest.raises(ValueError):
        sign_test(4, 3)


def test_mars_year_and_the_global_dust_storms() -> None:
    # published anchors: MY 34 began 2017-05-05; the 2018 storm (June-July 2018) was at Ls 185-230 of MY 34;
    # the 2007 storm (July 2007) at Ls 265-290 of MY 28; MY 27 began 2004-03-05
    assert mars_year("2018-06-20T00:00:00", 195.0) == 34
    assert mars_year("2017-05-10T00:00:00", 2.0) == 34
    assert mars_year("2017-04-30T00:00:00", 357.0) == 33
    assert mars_year("2007-07-15T00:00:00", 275.0) == 28
    assert mars_year("2004-03-10T00:00:00", 2.5) == 27
    assert in_global_dust_storm(34, 200.0) and in_global_dust_storm(28, 280.0)
    assert not in_global_dust_storm(34, 100.0) and not in_global_dust_storm(33, 200.0)
    with pytest.raises(ValueError):
        mars_year("2018-06-20T00:00:00", 400.0)


def test_across_sites_counts_and_tests_against_zero() -> None:
    r = across_sites([-1.0, -2.0, -0.5, 0.25, np.nan])
    assert (r["sites"], r["below"], r["above"]) == (4, 3, 1)
    assert r["mean"] == pytest.approx(-0.8125) and r["median"] == pytest.approx(-0.75)
    assert r["p_sign"] == pytest.approx(10 / 16)  # 2 * (1 + 4) / 2**4
    # sign flips of four values: |sum| >= 3.25 for the all-negative and all-positive draws and their one-off
    # neighbours that flip only the 0.25: 4 of 16
    assert r["p_sign_flip"] == pytest.approx(4 / 16)
    assert across_sites([])["sites"] == 0


def test_rank_correlation_exact_p_against_scipy() -> None:
    stats = pytest.importorskip("scipy.stats")
    from brainterrain.design import rank_correlation

    x = [1.0, 2.5, 3.0, 4.2, 5.1, 6.0, 7.7]
    y = [2.0, 1.0, 4.0, 3.0, 7.0, 5.0, 6.5]
    r = rank_correlation(x, y)
    ref = stats.permutation_test(
        (x,),
        lambda a: stats.spearmanr(a, y).statistic,
        permutation_type="pairings",
        n_resamples=np.inf,
    )
    assert r["n"] == 7 and r["exact"]
    assert r["rho"] == pytest.approx(stats.spearmanr(x, y).statistic)
    assert r["p"] == pytest.approx(ref.pvalue)
    # a perfect order of 5 values: only the identity and its reverse reach |rho| = 1, 2 of 120
    assert rank_correlation(range(5), range(5))["p"] == pytest.approx(2 / 120)
    # pairs with a missing value are dropped; too few left is refused
    assert rank_correlation([1, 2, 3, 4, np.nan], [1, 3, 2, 4, 9])["n"] == 4
    with pytest.raises(ValueError):
        rank_correlation([1, 2, np.nan], [1, 2, 3])
