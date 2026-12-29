"""Surface roughness from a terrain model: RMS height difference against lag, in tiles, and slope-matched ratios.

The deviogram nu(L) = sqrt(mean((z(x + L) - z(x))^2)) (Shepard et al. 2001) is taken along rows and columns
together after a least-squares plane is removed, so the regional slope does not count as roughness. Brain coral
ridges, 12–20 m apart, should raise nu near half their spacing; ground that is rougher everywhere (boulders,
older degraded surfaces) would raise it at every lag.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd


def _plane(z: np.ndarray, scale: float) -> tuple[float, float, float]:
    ny, nx = z.shape
    y, x = np.mgrid[0:ny, 0:nx] * scale
    ok = np.isfinite(z)
    a = np.column_stack([x[ok], y[ok], np.ones(int(ok.sum()))])
    (gx, gy, c), *_ = np.linalg.lstsq(a, z[ok], rcond=None)
    return float(gx), float(gy), float(c)


def plane_slope_deg(z: np.ndarray, scale: float) -> float:
    """Slope of the least-squares plane through ``z`` (pixels of ``scale`` metres), degrees."""
    gx, gy, _ = _plane(np.asarray(z, float), scale)
    return math.degrees(math.atan(math.hypot(gx, gy)))


def deviogram(z: np.ndarray, scale: float, lags_m: Sequence[float]) -> np.ndarray:
    """RMS height difference at each lag (metres), rows and columns pooled, plane removed, NaNs skipped."""
    z = np.asarray(z, float)
    if scale <= 0:
        raise ValueError("scale must be positive")
    gx, gy, c = _plane(z, scale)
    ny, nx = z.shape
    y, x = np.mgrid[0:ny, 0:nx] * scale
    r = z - (gx * x + gy * y + c)
    out = np.full(len(lags_m), np.nan)
    for i, lag in enumerate(lags_m):
        k = round(lag / scale)
        if k < 1:
            raise ValueError(f"lag {lag} m is below one pixel of {scale} m")
        if k >= min(ny, nx):
            continue
        d = np.concatenate(
            [(r[:, k:] - r[:, :-k]).ravel(), (r[k:, :] - r[:-k, :]).ravel()]
        )
        d = d[np.isfinite(d)]
        if d.size:
            out[i] = math.sqrt(float(np.mean(d * d)))
    return out


def tile_rows(
    dem: np.ndarray,
    scale: float,
    tile_m: float,
    lags_m: Sequence[float],
    region: Callable[[int, int, int], str | None],
    max_nan: float = 0.05,
) -> list[dict[str, Any]]:
    """One row per square tile of ``tile_m``: its region, plane slope and ``nu_<lag>m`` for each lag.

    ``region(row0, col0, size_px)`` names the tile ("inside", "outside", ...) or None to skip it. Tiles with
    more than ``max_nan`` of their pixels missing are skipped.
    """
    size = round(tile_m / scale)
    if size < 8:
        raise ValueError("tiles must be at least 8 pixels wide")
    ny, nx = dem.shape
    rows: list[dict[str, Any]] = []
    for r0 in range(0, ny - size + 1, size):
        for c0 in range(0, nx - size + 1, size):
            name = region(r0, c0, size)
            if name is None:
                continue
            z = np.asarray(dem[r0 : r0 + size, c0 : c0 + size], dtype=np.float64)
            bad = ~np.isfinite(z)
            if bad.mean() > max_nan:
                continue
            nu = deviogram(z, scale, lags_m)
            row: dict[str, Any] = {
                "row": r0 // size,
                "col": c0 // size,
                "region": name,
                "slope_deg": plane_slope_deg(z, scale),
            }
            row |= {f"nu_{lag:g}m": float(v) for lag, v in zip(lags_m, nu, strict=True)}
            rows.append(row)
    return rows


def slope_matched_ratio(
    inside: pd.DataFrame,
    outside: pd.DataFrame,
    col: str,
    bins: Sequence[float],
    min_tiles: int = 5,
) -> dict[str, Any]:
    """Ratio of inside to outside medians of ``col`` within slope bins, averaged in log, weighted by inside tiles.

    Bins with fewer than ``min_tiles`` on either side are left out; ``ratio`` is None when none are left.
    """
    logs, weights = [], []
    for lo, hi in itertools.pairwise(bins):
        a = inside.loc[
            (inside["slope_deg"] >= lo) & (inside["slope_deg"] < hi), col
        ].dropna()
        b = outside.loc[
            (outside["slope_deg"] >= lo) & (outside["slope_deg"] < hi), col
        ].dropna()
        if len(a) < min_tiles or len(b) < min_tiles:
            continue
        ma, mb = float(a.median()), float(b.median())
        if ma <= 0 or mb <= 0:
            continue
        logs.append(math.log(ma / mb))
        weights.append(len(a))
    if not logs:
        return {"ratio": None, "tiles_inside": 0, "bins": 0}
    w = np.asarray(weights, float)
    return {
        "ratio": float(math.exp(np.average(logs, weights=w))),
        "tiles_inside": int(w.sum()),
        "bins": len(logs),
    }
