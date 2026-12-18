"""Brain coral against matched control ground: is a factor different from chance?

Images are matched by stratum (hemisphere and latitude bin, optionally a longitude box for the
surrounding ground), so a factor that only follows latitude, such as an ice proxy, is not read as a
property of brain coral. Within each stratum every brain coral image is compared with every control
image; the pooled share of pairs where brain coral is higher is the AUC (0.5: no difference,
1 or 0: the factor separates the two). The p-value permutes the labels within strata.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class Contrast:
    """A factor at brain coral against its matched controls."""

    auc: float
    p: float
    median_target: float
    median_control: float
    n_target: int
    n_control: int
    n_strata: int


def strata(
    df: pd.DataFrame, lat_bin: float = 2.5, lon_bin: float | None = None
) -> np.ndarray:
    """Integer stratum per row: latitude bins (signed, so hemispheres differ), plus longitude boxes."""
    if lat_bin <= 0 or (lon_bin is not None and lon_bin <= 0):
        raise ValueError("bin widths must be positive")
    lat = np.floor(df["lat"].to_numpy(float) / lat_bin).astype(np.int64)
    if lon_bin is None:
        return lat
    lon = np.floor(np.mod(df["lon"].to_numpy(float), 360.0) / lon_bin).astype(np.int64)
    return lat * 10_000 + lon


def _weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


def _rank(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank().to_numpy()


def matched_contrast(
    values: ArrayLike,
    target: ArrayLike,
    stratum: ArrayLike,
    n_perm: int = 2000,
    seed: int = 0,
) -> Contrast:
    """Stratified AUC of ``values`` for ``target`` rows against the rest, with a permutation p-value.

    Rows with a missing value, and strata without both kinds of row, are left out.
    """
    x = np.asarray(values, dtype=float)
    t = np.asarray(target, dtype=bool)
    k = np.asarray(stratum)
    if not (len(x) == len(t) == len(k)):
        raise ValueError("values, target and stratum must have the same length")
    if n_perm < 1:
        raise ValueError("n_perm must be at least 1")
    ok = np.isfinite(x)
    x, t, k = x[ok], t[ok], k[ok]

    rng = np.random.default_rng(seed)
    pairs = 0.0
    u_obs = 0.0
    u_perm = np.zeros(n_perm)
    med_x: list[np.ndarray] = []
    med_w: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    n_t = n_c = n_s = 0
    for s in np.unique(k):
        m = k == s
        ts = t[m]
        nt, nc = int(ts.sum()), int((~ts).sum())
        if nt == 0 or nc == 0:
            continue
        r = _rank(x[m])
        base = nt * (nt + 1) / 2
        u_obs += r[ts].sum() - base
        # the same count of targets drawn at random from the stratum, n_perm times
        draws = np.argsort(rng.random((n_perm, nt + nc)), axis=1)[:, :nt]
        u_perm += r[draws].sum(axis=1) - base
        pairs += nt * nc
        targets.append(x[m][ts])
        med_x.append(x[m][~ts])
        med_w.append(np.full(nc, nt / nc))
        n_t, n_c, n_s = n_t + nt, n_c + nc, n_s + 1
    if pairs == 0:
        raise ValueError("no stratum holds both target and control rows")
    auc = u_obs / pairs
    dev = np.abs(u_perm / pairs - 0.5)
    p = (1 + np.sum(dev >= abs(auc - 0.5) - 1e-12)) / (n_perm + 1)
    return Contrast(
        auc=float(auc),
        p=float(p),
        median_target=float(np.median(np.concatenate(targets))),
        median_control=_weighted_median(np.concatenate(med_x), np.concatenate(med_w)),
        n_target=n_t,
        n_control=n_c,
        n_strata=n_s,
    )


@dataclass(frozen=True)
class SceneTest:
    """Brain coral in each scene against random patches of the same scene, the scene as the unit."""

    n: int
    below: int  # scenes below the random patches' central range
    above: int  # scenes above it
    higher: int  # scenes where brain coral is above the random patches' median
    p_outside: (
        float  # binomial: this many scenes outside the range by chance (two-sided)
    )
    p_sign: float  # sign test across scenes: brain coral on one side of the random median consistently (two-sided)


def _binom_sf(k: int, n: int, q: float) -> float:
    """P(X >= k) for X ~ Binomial(n, q)."""
    return float(
        sum(math.comb(n, i) * q**i * (1 - q) ** (n - i) for i in range(k, n + 1))
    )


def scene_test(
    inside: ArrayLike,
    random: ArrayLike,
    lo: ArrayLike,
    hi: ArrayLike,
    tail: float = 0.025,
) -> SceneTest:
    """Count scenes where brain coral falls outside the random patches' range [lo, hi], and on which side of their median.

    Under chance each scene falls below ``lo`` with probability ``tail`` and above ``hi`` with the same, and on either side
    of the median with probability one half. ``p_outside`` is twice the smaller binomial tail of the two counts;
    ``p_sign`` the two-sided sign test. A factor that differs scene by scene, but in either direction, passes the first
    and not the second.
    """
    x, r, a, b = (np.asarray(v, dtype=float) for v in (inside, random, lo, hi))
    if not (x.shape == r.shape == a.shape == b.shape):
        raise ValueError("inside, random, lo and hi must have the same length")
    if not 0 < tail < 0.5:
        raise ValueError("tail must be between 0 and 0.5")
    ok = np.isfinite(x) & np.isfinite(r) & np.isfinite(a) & np.isfinite(b)
    x, r, a, b = x[ok], r[ok], a[ok], b[ok]
    n, below, above = len(x), int(np.sum(x < a)), int(np.sum(x > b))
    higher, lower = int(np.sum(x > r)), int(np.sum(x < r))
    p_out = min(1.0, 2 * min(_binom_sf(below, n, tail), _binom_sf(above, n, tail)))
    m = higher + lower
    p_sign = min(1.0, 2 * _binom_sf(max(higher, lower), m, 0.5)) if m else 1.0
    return SceneTest(
        n=n, below=below, above=above, higher=higher, p_outside=p_out, p_sign=p_sign
    )


def sign_flip_p(
    x: ArrayLike, max_exact: int = 16, n_draws: int = 100_000, seed: int = 0
) -> float:
    """Two-sided p that the mean of ``x`` is zero, from flipping signs (exact up to ``max_exact`` values).

    Each value (a site's log ratio) is as likely positive as negative under the null; no normal shape is assumed.
    """
    v = np.asarray(x, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        raise ValueError("no values")
    obs = abs(v.sum())
    if n <= max_exact:
        signs = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
    else:
        signs = np.random.default_rng(seed).choice([-1, 1], size=(n_draws, n))
    s = np.abs(signs @ v)
    return float(np.mean(s >= obs - 1e-12))
