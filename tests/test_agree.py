"""Agreement between two instruments' per-image differences."""

from __future__ import annotations

import numpy as np
import pytest
from brainterrain import agree
from scipy.stats import spearmanr


def test_rank_correlation_equals_scipy_with_ties_and_gaps() -> None:
    rng = np.random.default_rng(0)
    a = np.round(rng.normal(size=60), 1)  # rounding makes ties
    b = 0.5 * a + rng.normal(size=60)
    b[[3, 17]] = np.nan
    a[40] = np.nan
    ok = np.isfinite(a) & np.isfinite(b)
    got = agree.agreement(a, b)
    assert got.n == ok.sum() == 57
    assert got.rho == pytest.approx(spearmanr(a[ok], b[ok]).statistic, abs=1e-12)
    assert got.same_sign == int((np.sign(a[ok]) == np.sign(b[ok])).sum())
    assert abs(got.p - spearmanr(a[ok], b[ok]).pvalue) < 0.02  # shuffled, against scipy's t approximation


def test_agreement_limits() -> None:
    x = np.arange(1.0, 21.0)
    up = agree.agreement(x, x**2)
    assert up.rho == pytest.approx(1.0) and up.p < 0.001 and up.same_sign == 20
    down = agree.agreement(x, -x)
    assert down.rho == pytest.approx(-1.0) and down.same_sign == 0
    few = agree.agreement(x[:4], x[:4])
    assert few.n == 4 and np.isnan(few.rho) and np.isnan(few.p)  # too few to say anything
    flat = agree.agreement(x, np.ones(20))
    assert np.isnan(flat.rho)
    with pytest.raises(ValueError, match="same length"):
        agree.agreement(x, x[:5])


def test_pairs_table_from_named_columns() -> None:
    rng = np.random.default_rng(1)
    base = rng.normal(size=40)
    cols = {"one": base, "two": base + 0.1 * rng.normal(size=40), "three": rng.normal(size=40)}
    rows = agree.pairs(cols, [("one", "two"), ("one", "three")])
    assert [r["a"] for r in rows] == ["one", "one"] and rows[0]["rho"] > 0.9 and abs(rows[1]["rho"]) < 0.5
    assert rows[0]["n"] == 40 and 0 <= rows[1]["p"] <= 1
    with pytest.raises(KeyError):
        agree.pairs(cols, [("one", "nine")])
