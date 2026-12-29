"""When the bands thawed, and when the ice table sat at the depth that sets crack spacing.

Reads the climate model's 20 Myr history (frames of 5 kyr, from Mars-Liquid-Water-Climatology) and its ice-table
depth at 40N by obliquity. Numpy only.
"""

from __future__ import annotations

import base64
import math
from typing import Any

import numpy as np


def decode_codes(b64: str) -> np.ndarray:
    """The explorer's per-latitude state: 0 no ice, 1 ice that never warms, 2 + n for n cycles a year."""
    return np.frombuffer(base64.b64decode(b64), dtype=np.uint8)


def activity_timeline(
    hist: dict[str, Any], bands: dict[str, tuple[float, float]], bin_kyr: int = 250
) -> dict[str, list[float]]:
    """Share of each band's latitudes with ice that thaws at least once a year, binned in time."""
    lat = np.asarray(hist["lat"], dtype=float)
    t = np.array([f["t"] for f in hist["frames"]], dtype=float)
    obl = np.array([f["obl"] for f in hist["frames"]], dtype=float)
    codes = np.array([decode_codes(f["s"]) for f in hist["frames"]])
    active = codes >= 3
    start = np.floor(t.min() / bin_kyr) * bin_kyr
    bins = np.arange(start, t.max() + 1, bin_kyr)
    out: dict[str, list[float]] = {"t_kyr": [], "obliquity": []}
    for name in bands:
        out[name] = []
    for b in bins:
        sel = (t >= b) & (t < b + bin_kyr)
        if not sel.any():
            continue
        out["t_kyr"].append(int(b))
        out["obliquity"].append(round(float(obl[sel].mean()), 2))
        for name, (lo, hi) in bands.items():
            m = (lat >= lo) & (lat <= hi)
            out[name].append(round(float(active[sel][:, m].mean()), 4))
    return out


def last_active(
    t: list[float], frac: list[float], threshold: float, bin_kyr: int
) -> int | None:
    """End of the latest time bin in which the band was active (kyr, negative = ago)."""
    hits = [ti for ti, f in zip(t, frac, strict=True) if f > threshold]
    return int(max(hits) + bin_kyr) if hits else None


def equatorward_edge(
    abs_lat: np.ndarray, value: np.ndarray, threshold: float
) -> float | None:
    """Lowest latitude (sorted ascending) where ``value`` reaches ``threshold``, interpolated linearly.

    NaN values count as below the threshold, so this also finds the edge of stable ice from a
    depth grid passed as ``np.isfinite(z)``.
    """
    v = np.nan_to_num(np.asarray(value, dtype=float), nan=-np.inf)
    hit = np.flatnonzero(v >= threshold)
    if not len(hit):
        return None
    k = int(hit[0])
    if k == 0 or not np.isfinite(v[k - 1]):
        return float(abs_lat[k])
    return float(
        abs_lat[k - 1]
        + (threshold - v[k - 1]) * (abs_lat[k] - abs_lat[k - 1]) / (v[k] - v[k - 1])
    )


def interp_ice(
    z: np.ndarray, elev: np.ndarray, lat: np.ndarray, e: float, la: float
) -> float:
    """Bilinear interpolation of an ice-table grid ``z[elevation, latitude]`` (NaN: no stable ice)."""
    i = int(np.clip(np.searchsorted(elev, e) - 1, 0, len(elev) - 2))
    j = int(np.clip(np.searchsorted(lat, la) - 1, 0, len(lat) - 2))
    fe = (e - elev[i]) / (elev[i + 1] - elev[i])
    fl = (la - lat[j]) / (lat[j + 1] - lat[j])
    fe, fl = float(np.clip(fe, 0, 1)), float(np.clip(fl, 0, 1))
    return float(
        z[i, j] * (1 - fe) * (1 - fl)
        + z[i + 1, j] * fe * (1 - fl)
        + z[i, j + 1] * (1 - fe) * fl
        + z[i + 1, j + 1] * fe * fl
    )


def last_time_at_or_above(
    t: np.ndarray, obl: np.ndarray, threshold: float
) -> float | None:
    """Latest time (kyr, negative = ago) at which the obliquity reached the threshold, frame by frame."""
    hit = np.asarray(obl) >= threshold
    return float(np.asarray(t)[hit].max()) if hit.any() else None


def obliquity_for_ice_depth(rows: list[dict[str, Any]], depth_m: float) -> float | None:
    """Obliquity at which the model's 40N ice table sits at depth_m, interpolated in log depth."""
    pts = sorted((r["ice_table_m"], r["obliquity"]) for r in rows if r["ice_table_m"])
    z = np.log([p[0] for p in pts])
    o = np.array([p[1] for p in pts])
    x = math.log(depth_m)
    if not (z.min() <= x <= z.max()):
        return None
    return float(np.interp(x, z, o))


def polygon_scale(
    rows: list[dict[str, Any]],
    t: np.ndarray,
    obl: np.ndarray,
    depth_m: tuple[float, float] = (0.10, 0.20),
    model_bias: float = 1.0,
) -> dict[str, Any]:
    """When the 40N ice table sat at the depth that gives ~20 m thermal contraction polygons.

    Mellon et al. (2008, JGR 113, E00A23, their Fig. 13a): ~20 m polygons need an ice table slightly
    deeper than 10 cm; below about 20 cm the stresses no longer crack the ground. The depths come
    from that paper, not from a model of ours. ``model_bias`` is how many times too deep the model's
    ice table is (about 8 at the Phoenix site), so the real depths are looked up at that multiple.
    """
    hi = obliquity_for_ice_depth(rows, depth_m[1] * model_bias)
    lo = obliquity_for_ice_depth(rows, depth_m[0] * model_bias)
    if hi is None and lo is not None:
        # Deeper than any stable ice: the window opens where ice first becomes stable.
        hi = min(r["obliquity"] for r in rows if r["ice_table_m"])
    if hi is None or lo is None:
        return {
            "depth_m": list(depth_m),
            "model_bias": model_bias,
            "obliquity_range": None,
            "last_kyr": None,
            "share_20myr": None,
        }
    inside = (np.asarray(obl) >= hi) & (np.asarray(obl) <= lo)
    return {
        "depth_m": list(depth_m),
        "model_bias": model_bias,
        "obliquity_range": [round(hi, 2), round(lo, 2)],
        "last_kyr": float(np.asarray(t)[inside].max()) if inside.any() else None,
        "share_20myr": float(inside.mean()),
    }
