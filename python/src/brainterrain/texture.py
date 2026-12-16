"""Texture of a terrain-model tile beyond its roughness, and a null for roughness ratios.

Builds on ``brainterrain.roughness`` (the deviogram and the slope-matched ratio): a tile also gets the
direction its plane faces (for frost, which lasts on pole-facing ground) and its Hurst exponent H
(nu ~ L^H, Shepard et al. 2001, JGR 106:32777). ``patch_null`` lays fake clumped patches on ground without
brain coral, so a ratio can be read against what any patch of ordinary ground gives.

Units: heights and lags in metres; slopes in degrees; downhill measured from +x (east) with +y south.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from brainterrain.roughness import deviogram, slope_matched_ratio

SLOPE_BINS = (0.0, 2.0, 5.0, 10.0, 20.0, 90.0)  # as story/dtm_roughness.py
DEFAULT_LAGS_M = (4.0, 8.0, 16.0, 32.0)


def detrend_plane(z: ArrayLike, scale: float) -> tuple[np.ndarray, float, float]:
    """Heights less their least-squares plane, the plane's slope and its downhill direction (degrees)."""
    a = np.asarray(z, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("heights must be a 2-D array")
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    ok = np.isfinite(a)
    if ok.sum() < 3:
        raise ValueError("fewer than three valid heights")
    y, x = np.mgrid[0 : a.shape[0], 0 : a.shape[1]] * scale
    design = np.column_stack([x[ok], y[ok], np.ones(ok.sum())])
    (gx, gy, c), *_ = np.linalg.lstsq(design, a[ok], rcond=None)
    residual = a - (gx * x + gy * y + c)
    slope = math.degrees(math.atan(math.hypot(gx, gy)))
    downhill = math.degrees(math.atan2(-gy, -gx)) % 360.0
    return residual, slope, downhill


def hurst_exponent(lags_m: Sequence[float], nu: ArrayLike) -> float:
    """Slope of log nu against log lag (least squares over the finite, positive values)."""
    lag = np.asarray(lags_m, dtype=float)
    v = np.asarray(nu, dtype=float)
    ok = np.isfinite(v) & (v > 0) & (lag > 0)
    if ok.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(lag[ok]), np.log(v[ok]), 1)[0])


def tile_texture(
    z: ArrayLike,
    scale: float,
    lags_m: Sequence[float] = DEFAULT_LAGS_M,
    max_missing: float = 0.05,
) -> dict[str, float] | None:
    """Plane slope, roughness at each lag (``nu_<L>m``, metres) and Hurst exponent of one tile.

    None when more than ``max_missing`` of the tile has no height.
    """
    a = np.asarray(z, dtype=np.float64)
    if not 0 <= max_missing < 1:
        raise ValueError("max_missing must be from 0 to 1")
    if a.size == 0 or np.mean(~np.isfinite(a)) > max_missing:
        return None
    _, slope, downhill = detrend_plane(a, scale)
    nu = deviogram(a, scale, lags_m)
    out: dict[str, float] = {"slope_deg": slope, "downhill_deg": downhill}
    for lag, v in zip(lags_m, nu, strict=True):
        out[f"nu_{lag:g}m"] = float(v)
    out["hurst"] = hurst_exponent(lags_m, nu)
    return out


def patch_null(
    values: ArrayLike,
    slopes: ArrayLike,
    rows: ArrayLike,
    cols: ArrayLike,
    share: float = 0.3,
    block: int = 8,
    reps: int = 500,
    seed: int = 0,
) -> np.ndarray:
    """Slope-matched ratios of fake patches on ground without brain coral.

    Each fake patch is a random set of ``block`` x ``block`` tile squares grown until it holds ``share``
    of the tiles, so it is clumped like a real brain coral outline rather than scattered.
    """
    if not 0 < share < 1:
        raise ValueError("share must be between 0 and 1")
    if block < 1 or reps < 1:
        raise ValueError("block and reps must be at least 1")
    v, s = np.asarray(values, float), np.asarray(slopes, float)
    r, c = np.asarray(rows, int), np.asarray(cols, int)
    if not (len(v) == len(s) == len(r) == len(c)):
        raise ValueError("values, slopes, rows and cols must have the same length")
    key = (r // block) * 1_000_003 + (c // block)
    blocks, inverse = np.unique(key, return_inverse=True)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for k in range(reps):
        order = rng.permutation(len(blocks))
        take = order[
            : max(1, int(np.searchsorted(np.cumsum(counts[order]), share * len(v))) + 1)
        ]
        inside = np.isin(inverse, take)
        if inside.all():
            inside[inverse == take[-1]] = False
        frame = pd.DataFrame({"v": v, "slope_deg": s})
        ratio = slope_matched_ratio(frame[inside], frame[~inside], "v", SLOPE_BINS)[
            "ratio"
        ]
        out[k] = np.nan if ratio is None else ratio
    return out


def geo_mean_tail(
    observed: ArrayLike,
    fake: ArrayLike,
    draws: int = 10_000,
    seed: int = 0,
    lower: bool = True,
) -> float:
    """How often the geometric mean of as many fake ratios as observed sites is as far out as observed.

    ``lower``: as low or lower; else as high or higher. Counted as (k + 1) / (draws + 1).
    """
    obs = np.log(np.asarray(observed, float))
    pool = np.log(np.asarray(fake, float))
    obs, pool = obs[np.isfinite(obs)], pool[np.isfinite(pool)]
    if not len(obs) or not len(pool):
        raise ValueError("no observed or no fake ratios")
    rng = np.random.default_rng(seed)
    sims = pool[rng.integers(0, len(pool), size=(draws, len(obs)))].mean(axis=1)
    k = int(np.sum(sims <= obs.mean())) if lower else int(np.sum(sims >= obs.mean()))
    return (k + 1) / (draws + 1)
