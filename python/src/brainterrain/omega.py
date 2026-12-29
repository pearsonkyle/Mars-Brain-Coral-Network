"""OMEGA (Mars Express) global maps: read, scale, and sample at a site and in a ring around it.

The maps are the OMEGA team's global spectral-parameter products (Ody et al. 2012, JGR 117, E00J14;
MEX-M-OMEGA-5-DDR-GLOBAL-MAPS-V1.0): simple cylindrical, 40 pixels per degree, 16-bit integers with a scale and
offset in the label. They are about 1.5 km a pixel, so they compare a place with its region, not the inside of a
HiRISE image with its outside (CRISM does that: ``brainterrain.crism``).

No network and no plotting here; examples/08 downloads the maps.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

_KEYS = ("LINES", "LINE_SAMPLES", "SAMPLE_BITS", "MAP_RESOLUTION", "OFFSET", "SCALING_FACTOR", "MISSING_CONSTANT")


def parse_map_label(text: str) -> dict[str, Any]:
    """Size, resolution, scaling and missing value of a global map's PDS3 label."""
    out: dict[str, Any] = {}
    for key in _KEYS:
        m = re.search(rf"^\s*{key}\s*=\s*([-+0-9.eE]+)", text, re.MULTILINE)
        if not m:
            raise ValueError(f"label has no {key}")
        v = float(m.group(1))
        out[key] = int(v) if key in ("LINES", "LINE_SAMPLES", "SAMPLE_BITS", "MISSING_CONSTANT") else v
    if "SIMPLE CYLINDRICAL" not in text:
        raise ValueError("only simple cylindrical maps are read")
    return out


def scale(raw: ArrayLike, label: dict[str, Any]) -> np.ndarray:
    """Stored integers to values: OFFSET + raw x SCALING_FACTOR, the missing constant to NaN."""
    a = np.asarray(raw)
    out = label["OFFSET"] + a.astype(np.float32) * np.float32(label["SCALING_FACTOR"])
    out[a == label["MISSING_CONSTANT"]] = np.nan
    return out


@dataclass(frozen=True)
class MapGrid:
    """A global simple cylindrical grid: line 0 at 90 N, sample 0 at 180 W, ``ppd`` pixels per degree."""

    lines: int
    samples: int
    ppd: float

    def pixel(self, lat: float, lon: float) -> tuple[int, int]:
        if not -90.0 <= lat <= 90.0:
            raise ValueError("latitude must be between -90 and 90")
        line = min(int((90.0 - lat) * self.ppd), self.lines - 1)
        sample = int(((lon + 180.0) % 360.0) * self.ppd) % self.samples
        return line, sample

    def centres(self) -> tuple[np.ndarray, np.ndarray]:
        """Latitude of every line and east longitude (-180 to 180) of every sample, at pixel centres."""
        return 90.0 - (np.arange(self.lines) + 0.5) / self.ppd, -180.0 + (np.arange(self.samples) + 0.5) / self.ppd


def angular_distance(lat1: ArrayLike, lon1: ArrayLike, lat2: ArrayLike, lon2: ArrayLike) -> np.ndarray:
    """Great-circle distance in degrees (haversine)."""
    p1, p2 = np.radians(np.asarray(lat1, float)), np.radians(np.asarray(lat2, float))
    dl = np.radians(np.asarray(lon2, float) - np.asarray(lon1, float))
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0))))


def nearest_distance(lat: ArrayLike, lon: ArrayLike, lat_to: ArrayLike, lon_to: ArrayLike) -> np.ndarray:
    """For each point, the distance in degrees to the nearest of a set of places."""
    la, lo = np.asarray(lat, float)[:, None], np.asarray(lon, float)[:, None]
    return angular_distance(la, lo, np.asarray(lat_to, float)[None, :], np.asarray(lon_to, float)[None, :]).min(axis=1)


def _window(values: np.ndarray, grid: MapGrid, lat: float, lon: float, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """The values within a box that holds the circle, and their distance from the centre (wrapping in longitude)."""
    if not -90.0 <= lat <= 90.0:
        raise ValueError("latitude must be between -90 and 90")
    lats, lons = grid.centres()
    rows = np.where(np.abs(lats - lat) <= radius)[0]
    reach = min(180.0, radius / max(np.cos(np.radians(min(89.0, abs(lat) + radius))), 1e-3))
    dlon = (lons - lon + 180.0) % 360.0 - 180.0
    cols = np.where(np.abs(dlon) <= reach)[0]
    if rows.size == 0 or cols.size == 0:
        return np.empty(0), np.empty(0)
    sub = np.asarray(values[rows[0] : rows[-1] + 1][:, cols], float)
    return sub, angular_distance(lats[rows][:, None], lons[cols][None, :], lat, lon)


def disc_median(values: np.ndarray, grid: MapGrid, lat: float, lon: float, radius: float, min_pixels: int = 5) -> float:
    """Median of the map within ``radius`` degrees of a place; NaN with fewer than ``min_pixels`` valid pixels."""
    return ring_median(values, grid, lat, lon, 0.0, radius, min_pixels)


def ring_median(
    values: np.ndarray, grid: MapGrid, lat: float, lon: float, inner: float, outer: float, min_pixels: int = 5
) -> float:
    """Median of the map between ``inner`` and ``outer`` degrees from a place: its neighbouring region."""
    if not 0.0 <= inner < outer:
        raise ValueError("need 0 <= inner < outer")
    sub, d = _window(values, grid, lat, lon, outer)
    if sub.size == 0:
        return float("nan")
    v = sub[(d >= inner) & (d < outer)]
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size >= min_pixels else float("nan")
