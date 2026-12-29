"""Elevation and surface pressure.

Surface pressure follows an isothermal atmosphere: P = P0 exp(-h / H), with P0 the annual-mean
pressure at the MOLA datum and H the scale height. With water vapour well mixed near the surface,
the vapour density at the ground scales the same way, which is how elevation enters the ice table.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Annual-mean surface pressure at the MOLA datum [Pa].
DATUM_PRESSURE_PA = 610.0
#: Pressure scale height near the surface [m].
SCALE_HEIGHT_M = 11_100.0
#: Triple point of water [Pa]; below it liquid water cannot be stable at any temperature.
TRIPLE_POINT_PA = 611.657


def surface_pressure(h: float | np.ndarray, p0: float = DATUM_PRESSURE_PA,
                     scale_height: float = SCALE_HEIGHT_M) -> np.ndarray:
    """Annual-mean surface pressure [Pa] at elevation ``h`` [m]."""
    return p0 * np.exp(-np.asarray(h, dtype=float) / scale_height)


@dataclass(frozen=True)
class ElevationGrid:
    """Regular latitude-longitude elevation grid; lat and lon are cell centres in degrees."""

    elevation: np.ndarray  # (lat, lon) metres
    lat: np.ndarray
    lon: np.ndarray  # -180..180

    def sample(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Elevation of the nearest cell for each point; longitudes may be 0-360 or -180-180."""
        lat = np.asarray(lat, dtype=float)
        if np.any(np.abs(lat) > 90):
            raise ValueError("latitude out of range")
        lon = (np.asarray(lon, dtype=float) + 180.0) % 360.0 - 180.0
        i = np.abs(self.lat[None, :] - lat[:, None]).argmin(axis=1)
        d = np.abs((self.lon[None, :] - lon[:, None] + 180.0) % 360.0 - 180.0)
        return self.elevation[i, d.argmin(axis=1)].astype(float)


def load_elevation(path: Path) -> ElevationGrid:
    with np.load(path) as d:
        return ElevationGrid(elevation=d["elevation"].astype(float), lat=d["lat"], lon=d["lon"])
