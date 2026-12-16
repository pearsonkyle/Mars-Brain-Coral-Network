"""Tests for brainterrain.contrast: brain coral against matched control ground."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from brainterrain.contrast import matched_contrast, strata


def _frame(
    n_target: int,
    n_pool: int,
    shift: float,
    seed: int = 0,
    pool_lat: tuple[float, float] = (30, 50),
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    lat = np.concatenate(
        [rng.uniform(36, 46, n_target), rng.uniform(*pool_lat, n_pool)]
    )
    # the factor depends on latitude, as ice proxies and thermal inertia do
    x = lat * 0.5 + rng.normal(size=n_target + n_pool)
    x[:n_target] += shift
    return pd.DataFrame(
        {
            "lat": lat,
            "lon": rng.uniform(0, 360, n_target + n_pool),
            "x": x,
            "target": np.r_[np.ones(n_target, bool), np.zeros(n_pool, bool)],
        }
    )


def test_strata_split_by_hemisphere_and_latitude_bin() -> None:
    df = pd.DataFrame(
        {"lat": [41.0, 41.9, 43.0, -41.0], "lon": [10.0, 200.0, 10.0, 10.0]}
    )
    k = strata(df, lat_bin=2.5)
    assert k[0] == k[1] != k[2]
    assert k[0] != k[3]
    box = strata(df, lat_bin=2.5, lon_bin=5.0)
    assert box[0] != box[1]


def test_no_difference_gives_auc_near_half_and_no_detection() -> None:
    ps = []
    for seed in range(20):
        df = _frame(80, 800, shift=0.0, seed=seed)
        r = matched_contrast(df.x, df.target, strata(df, 2.5), n_perm=400, seed=seed)
        ps.append(r.p)
        assert abs(r.auc - 0.5) < 0.12
    # under the null the p-values are roughly uniform: few below 0.05
    assert np.mean(np.array(ps) < 0.05) <= 0.15


def test_latitude_alone_is_not_mistaken_for_a_difference() -> None:
    # targets sit at 36-46 where x is high; an unmatched comparison would call them different
    df = _frame(100, 1000, shift=0.0, seed=7, pool_lat=(20, 50))
    whole = matched_contrast(
        df.x, df.target, np.zeros(len(df), int), n_perm=400, seed=1
    )
    matched = matched_contrast(df.x, df.target, strata(df, 2.5), n_perm=400, seed=1)
    assert whole.p < 0.01
    assert matched.p > 0.05


def test_a_real_shift_is_found_with_its_size() -> None:
    df = _frame(100, 1000, shift=1.0, seed=3)
    r = matched_contrast(df.x, df.target, strata(df, 2.5), n_perm=1000, seed=0)
    assert r.p < 0.01
    assert r.auc > 0.7
    assert r.median_target - r.median_control == pytest.approx(1.0, abs=0.4)


def test_one_stratum_agrees_with_mann_whitney() -> None:
    stats = pytest.importorskip("scipy.stats")
    df = _frame(60, 300, shift=0.4, seed=5)
    k = np.zeros(len(df), int)
    r = matched_contrast(df.x, df.target, k, n_perm=20000, seed=2)
    mw = stats.mannwhitneyu(df.x[df.target], df.x[~df.target])
    assert r.auc == pytest.approx(mw.statistic / (60 * 300), abs=1e-9)
    assert r.p == pytest.approx(mw.pvalue, abs=0.01)


def test_targets_without_controls_are_dropped_and_counted() -> None:
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, np.nan],
            "target": [True, True, False, False, True],
            "k": [0, 1, 0, 0, 0],
        }
    )
    r = matched_contrast(df.x, df.target, df.k, n_perm=50, seed=0)
    assert r.n_target == 1  # stratum 1 has no control, the NaN is dropped
    assert r.n_control == 2


def test_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        matched_contrast(pd.Series([1.0]), pd.Series([True]), [0], n_perm=0)
    with pytest.raises(ValueError):
        matched_contrast(pd.Series([1.0, 2.0]), pd.Series([True]), [0, 0])


def test_holm_against_hand_computed_values() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "story"))
    from make_contrast import holm

    # sorted 0.01, 0.03, 0.04 -> 3*0.01, 2*0.03, max(1*0.04, 0.06)
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_published_contrast_follows_its_rule() -> None:
    import json

    path = (
        Path(__file__).resolve().parents[1]
        / "site"
        / "public"
        / "data"
        / "contrast.json"
    )
    out = json.loads(path.read_text())
    assert set(out["tests"]) == {"band", "region", "rejected"}
    for rows in out["tests"].values():
        for r in rows:
            assert 0.0 <= r["auc"] <= 1.0
            assert r["p_holm"] >= r["p"] - 1e-9
            assert r["distinguishes"] == (
                r["p_holm"] < out["alpha"] and r["p_fine_holm"] < out["alpha"]
            )


def test_scene_test_counts_and_binomial_tails() -> None:
    from brainterrain.contrast import scene_test

    inside = [1.0, 1.0, 1.0, 5.0]
    rand = [2.5, 2.5, 2.0, 2.0]
    lo = [2.0, 2.0, 0.0, 0.0]
    hi = [3.0, 3.0, 3.0, 3.0]
    r = scene_test(inside, rand, lo, hi, tail=0.025)
    assert (r.below, r.above, r.higher, r.n) == (2, 1, 1, 4)
    # P(X >= 2) and P(X >= 1), X ~ Binomial(4, 0.025)
    p2 = 1 - 0.975**4 - 4 * 0.025 * 0.975**3
    assert r.p_outside == pytest.approx(2 * p2)
    # 3 of 4 on one side: sign test 2 * P(X >= 3 | n=4, 1/2) = 2 * 5/16
    assert r.p_sign == pytest.approx(10 / 16)


def test_scene_test_against_scipy() -> None:
    stats = pytest.importorskip("scipy.stats")
    from brainterrain.contrast import scene_test

    r = scene_test([0.0] * 9 + [1.5], [1.0] * 10, [0.5] * 10, [2.0] * 10)
    assert r.p_outside == pytest.approx(min(1.0, 2 * stats.binom.sf(8, 10, 0.025)))
    assert r.p_sign == pytest.approx(stats.binomtest(9, 10, 0.5).pvalue)
    with pytest.raises(ValueError):
        scene_test([1.0], [1.0], [2.0], [1.5, 2.0])


def test_mixed_directions_fail_the_sign_test() -> None:
    from brainterrain.contrast import scene_test

    r = scene_test([0.0] * 5 + [3.0] * 5, [1.0] * 10, [0.5] * 10, [2.0] * 10)
    assert r.p_outside < 1e-4
    assert r.p_sign == pytest.approx(1.0)


def test_sign_p_against_hand_values() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "story"))
    from make_contrast import _sign_p

    assert _sign_p(9, 1) == pytest.approx(2 * 11 / 1024)
    assert _sign_p(5, 5) == pytest.approx(1.0)
    assert _sign_p(0, 0) == 1.0


def test_stereo_pairs_count_once() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "story"))
    from make_contrast import by_site

    d = pd.DataFrame(
        {
            "scene": ["ESP_035862_2195", "ESP_035928_2195", "ESP_016287_2205"],
            "factor": ["f", "f", "f"],
            "inside": [1.0, 3.0, 5.0],
            "outside": [1.0, 1.0, 1.0],
            "random": [1.0, 1.0, 1.0],
            "random_lo": [0.0, 0.0, 0.0],
            "random_hi": [2.0, 2.0, 2.0],
        }
    )
    s = by_site(d)
    assert len(s) == 2
    assert s.set_index("site").loc["ESP_035862", "inside"] == pytest.approx(2.0)


def test_sign_flip_is_exact_for_small_samples() -> None:
    from brainterrain.contrast import sign_flip_p

    # all three below zero: only the all-negative and all-positive flips are as extreme -> 2/8
    assert sign_flip_p([-1.0, -2.0, -3.0]) == pytest.approx(2 / 8)
    # symmetric data: every flip is at least as extreme as a zero mean
    assert sign_flip_p([-1.0, 1.0]) == pytest.approx(1.0)


def test_sign_flip_close_to_t_test_for_normal_data() -> None:
    stats = pytest.importorskip("scipy.stats")
    from brainterrain.contrast import sign_flip_p

    rng = np.random.default_rng(4)
    x = rng.normal(-0.3, 0.3, 12)
    assert sign_flip_p(x) == pytest.approx(stats.ttest_1samp(x, 0).pvalue, abs=0.02)
