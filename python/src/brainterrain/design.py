"""The sample design shared by every inside-against-outside comparison at the terrain-model sites.

Texture (HiRISE DTM roughness), brightness (CTX) and temperature (THEMIS) are compared on the same 128 m tiles with
the same rules, so their results can be read side by side:

- strata: slope bin (``SLOPE_EDGES``) x facing (north, east, south, west; flat ground under 2 degrees is one
  stratum), so that illumination and slope are matched;
- core tiles: a tile counts only when its eight neighbours are in the same region (a buffer of one tile at the
  mask edge, and at the edge of the data);
- estimator: median inside minus median outside within each stratum, averaged with the inside counts as weights
  (``matched_difference``); for positive quantities the same on logs, as a ratio (``matched_ratio``);
- tests across images or sites: the two-sided sign test (``sign_test``);
- images taken in a global dust storm are flagged (``mars_year``, ``in_global_dust_storm``).

numpy only.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

SLOPE_EDGES = (
    0.0,
    2.0,
    5.0,
    10.0,
    20.0,
    90.0,
)  # degrees; the bins of story/dtm_roughness.py
FLAT_BIN = 0  # facing is ignored in this slope bin
MIN_PER_STRATUM = 5
MIN_TILES = 30  # matched tiles needed on each side for a comparison to count
GLOBAL_DUST_STORMS = (
    (28, 260.0, 320.0),
    (34, 185.0, 260.0),
)  # Mars year, Ls from, Ls to
_MY1_START = dt.datetime(1955, 4, 11, tzinfo=dt.UTC)  # Clancy et al. (2000) numbering
_MARS_YEAR_DAYS = 686.973


def strata(slope_deg: ArrayLike, downhill_deg: ArrayLike) -> np.ndarray:
    """Stratum id per tile: 10 x slope bin + facing (0 north, 1 east, 2 south, 3 west; 9 on flat ground).

    ``downhill_deg`` is measured from east toward south (brainterrain.texture), so azimuth = downhill + 90.
    """
    slope = np.asarray(slope_deg, float)
    down = np.asarray(downhill_deg, float)
    if slope.shape != down.shape:
        raise ValueError("slope and downhill direction must have the same length")
    if np.any(slope[np.isfinite(slope)] < 0):
        raise ValueError("slopes must not be negative")
    s = np.clip(np.digitize(slope, SLOPE_EDGES) - 1, 0, len(SLOPE_EDGES) - 2)
    facing = ((((down + 90.0) % 360.0) + 45.0) // 90.0).astype(int) % 4
    return s * 10 + np.where(s == FLAT_BIN, 9, facing)


def core_tiles(row: ArrayLike, col: ArrayLike, region: ArrayLike) -> np.ndarray:
    """True where all eight neighbours of a tile exist and share its region."""
    r, c, g = np.asarray(row), np.asarray(col), np.asarray(region)
    if not (r.shape == c.shape == g.shape):
        raise ValueError("row, col and region must have the same length")
    if r.size == 0:
        return np.zeros(0, dtype=bool)
    r0, c0 = r.astype(int) - int(r.min()) + 1, c.astype(int) - int(c.min()) + 1
    code = np.unique(g, return_inverse=True)[1] + 1  # 0 is a missing tile
    grid = np.zeros((r0.max() + 2, c0.max() + 2), dtype=np.int32)
    grid[r0, c0] = code
    same = np.ones(r.shape, dtype=bool)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            same &= grid[r0 + i, c0 + j] == code
    return same


@dataclass(frozen=True)
class Difference:
    difference: float  # inside minus outside (matched_difference) or inside / outside (matched_ratio)
    n_target: int
    n_control: int
    n_strata: int


def matched_difference(
    values: ArrayLike,
    target: ArrayLike,
    stratum: ArrayLike,
    min_n: int = MIN_PER_STRATUM,
) -> Difference:
    """Median of the target minus median of the control within each stratum, averaged with the target counts as
    weights. Strata with fewer than ``min_n`` finite values on either side are left out."""
    v = np.asarray(values, float)
    t = np.asarray(target, bool)
    s = np.asarray(stratum)
    if not (v.shape == t.shape == s.shape):
        raise ValueError("values, target and stratum must have the same length")
    ok = np.isfinite(v)
    diffs, weights, n_t, n_c = [], [], 0, 0
    for k in np.unique(s[ok]):
        a = v[ok & (s == k) & t]
        b = v[ok & (s == k) & ~t]
        if len(a) < min_n or len(b) < min_n:
            continue
        diffs.append(float(np.median(a) - np.median(b)))
        weights.append(len(a))
        n_t += len(a)
        n_c += len(b)
    if not diffs:
        return Difference(math.nan, 0, 0, 0)
    return Difference(float(np.average(diffs, weights=weights)), n_t, n_c, len(diffs))


def matched_ratio(
    values: ArrayLike,
    target: ArrayLike,
    stratum: ArrayLike,
    min_n: int = MIN_PER_STRATUM,
) -> Difference:
    """``matched_difference`` on logs, returned as a ratio; values that are not positive are left out."""
    v = np.asarray(values, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.where(v > 0, np.log(v), np.nan)
    d = matched_difference(logs, target, stratum, min_n)
    return Difference(
        math.exp(d.difference) if d.n_strata else math.nan,
        d.n_target,
        d.n_control,
        d.n_strata,
    )


def sign_test(k: int, n: int) -> float:
    """Two-sided sign test: the chance of k or fewer (or as few on the other side) of n under a fair coin."""
    if n < 0 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, j) for j in range(min(k, n - k) + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def mars_year(utc: str, ls: float) -> int:
    """Mars year (Clancy et al. 2000) of a UTC time (ISO) with its solar longitude."""
    if not 0.0 <= ls <= 360.0:
        raise ValueError("solar longitude must be in [0, 360]")
    t = dt.datetime.fromisoformat(utc.strip()[:19]).replace(tzinfo=dt.UTC)
    years = (t - _MY1_START).total_seconds() / 86400.0 / _MARS_YEAR_DAYS
    return round(years - ls / 360.0) + 1


def in_global_dust_storm(year: int, ls: float) -> bool:
    return any(year == y and lo <= ls <= hi for y, lo, hi in GLOBAL_DUST_STORMS)


def across_sites(effects: ArrayLike) -> dict[str, float | int | None]:
    """One number per site (a difference, a log ratio, a contrast less 0.5) tested against zero across sites:
    how many are below and above, their mean and median, the sign test and the sign-flip test of the mean.

    Sites are the independent units: images of one site share its ground and its mask.
    """
    from brainterrain.contrast import sign_flip_p  # contrast does not import design

    v = np.asarray(effects, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {
            "sites": 0,
            "below": 0,
            "above": 0,
            "mean": None,
            "median": None,
            "p_sign": None,
            "p_sign_flip": None,
        }
    below = int((v < 0).sum())
    return {
        "sites": len(v),
        "below": below,
        "above": int((v > 0).sum()),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "p_sign": sign_test(below, len(v)),
        "p_sign_flip": sign_flip_p(v),
    }


def rank_correlation(
    x: ArrayLike,
    y: ArrayLike,
    max_exact: int = 9,
    n_draws: int = 100_000,
    seed: int = 0,
) -> dict[str, float | int | bool]:
    """Spearman's rho of one value per site against another, with a two-sided permutation p.

    Every pairing of the two lists is as likely as the one seen under the null; all are counted up to
    ``max_exact`` sites (9! = 362,880), otherwise ``n_draws`` random ones. Pairs with a missing value are dropped.
    """
    from itertools import permutations

    a, b = np.asarray(list(x), float), np.asarray(list(y), float)
    if a.shape != b.shape:
        raise ValueError("x and y must have the same length")
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    n = len(a)
    if n < 3:
        raise ValueError("a rank correlation needs at least 3 pairs")
    ra, rb = _ranks(a), _ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    norm = math.sqrt(float((ra * ra).sum() * (rb * rb).sum()))
    if norm == 0:
        raise ValueError("one of the lists has no spread")
    rho = float((ra * rb).sum() / norm)
    exact = n <= max_exact
    if exact:
        orders = np.array(list(permutations(range(n))))
    else:
        rng = np.random.default_rng(seed)
        orders = np.array([rng.permutation(n) for _ in range(n_draws)])
    null = np.abs((ra[orders] * rb).sum(axis=1) / norm)
    hits = int((null >= abs(rho) - 1e-12).sum())
    p = hits / len(orders) if exact else (hits + 1) / (len(orders) + 1)
    return {"rho": rho, "p": float(p), "n": n, "exact": exact}


def _ranks(v: np.ndarray) -> np.ndarray:
    """Ranks from 1, ties sharing their average."""
    order = np.argsort(v, kind="stable")
    ranks = np.empty(len(v), float)
    ranks[order] = np.arange(1, len(v) + 1)
    for value in np.unique(v):
        tie = v == value
        ranks[tie] = ranks[tie].mean()
    return ranks
