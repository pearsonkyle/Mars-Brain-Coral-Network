"""MARCI (MRO Mars Color Imager) helpers: where a swath's ground track is at a latitude, and forward binning.

MARCI images are pole-to-pole push-frame swaths, about 0.5 to 1 km per pixel under the spacecraft and coarser toward
the edges. The archive's index gives a swath's centre only; ``track_longitude`` carries the ground track to another
latitude so that swaths passing nearly over a site can be chosen before anything is downloaded. Calibration and
geometry are done by ISIS in ``story/marci_series.py``; pixels are then binned forward onto a local grid
(``forward_bin``), which needs no inverse camera model. numpy only.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

MRO_INCLINATION_DEG = 92.65
MRO_PERIOD_S = 6720.0  # about 112 minutes
MARS_SOL_S = 88775.244


def _along(lat: float, inclination: float) -> tuple[float, float]:
    """Argument of latitude (rad) of the northbound track at ``lat`` and its inertial longitude from the node."""
    s = math.sin(math.radians(lat)) / math.sin(math.radians(inclination))
    if abs(s) > 1.0:
        raise ValueError(
            f"latitude {lat} is beyond the reach of an orbit inclined {inclination} degrees"
        )
    u = math.asin(s)
    return u, math.atan2(math.cos(math.radians(inclination)) * math.sin(u), math.cos(u))


def track_longitude(
    lat: float,
    ref_lat: float,
    ref_lon: float,
    inclination: float = MRO_INCLINATION_DEG,
    period_s: float = MRO_PERIOD_S,
    sol_s: float = MARS_SOL_S,
) -> float:
    """East longitude of a northbound (day side) circular-orbit ground track at ``lat``, given a point on it.

    The track turns with the orbit's inclination and falls west as the planet rotates under it.
    """
    if period_s <= 0 or sol_s <= 0:
        raise ValueError("period and sol must be positive")
    u, lam = _along(lat, inclination)
    u0, lam0 = _along(ref_lat, inclination)
    rotation = 360.0 * (u - u0) / (2.0 * math.pi) * period_s / sol_s
    return (ref_lon + math.degrees(lam - lam0) - rotation) % 360.0


def forward_bin(
    values: ArrayLike, x: ArrayLike, y: ArrayLike, cell: float, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the values falling in each cell of a grid (x right, y down, origin at the top left corner), and
    the counts. Points off the grid and non-finite values are left out; empty cells are NaN."""
    v, x, y = np.asarray(values, float), np.asarray(x, float), np.asarray(y, float)
    if not (v.shape == x.shape == y.shape):
        raise ValueError("values, x and y must have the same length")
    if cell <= 0:
        raise ValueError("cell size must be positive")
    col, row = np.floor(x / cell).astype(int), np.floor(y / cell).astype(int)
    ok = np.isfinite(v) & (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
    total = np.zeros(shape)
    count = np.zeros(shape, dtype=int)
    np.add.at(total, (row[ok], col[ok]), v[ok])
    np.add.at(count, (row[ok], col[ok]), 1)
    with np.errstate(invalid="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan), count
