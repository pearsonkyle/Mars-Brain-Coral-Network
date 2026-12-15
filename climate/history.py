"""Mars orbital history (Laskar et al. 2004) and time weighting of the model grid.

The thermal model is run on a grid of obliquities for two perihelion seasons
(Ls 251, today, and Ls 71, its opposite). To follow the last 20 Myr we interpolate
that grid in obliquity and blend the two perihelion cases by where perihelion falls,
scaled by eccentricity. This is an approximation to re-running the model at every
step, and it is stated wherever the results are shown.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Where the Laskar 2004 Mars solution is served (21 Myr back, 1 kyr steps).
LASKAR_URL = "https://vo.imcce.fr/insola/earth/online/mars/La2003-04/INSOLN.LA2004.MARS.ASC"
#: Eccentricity the model grid was run at.
REFERENCE_ECCENTRICITY = 0.0934
#: Ls of perihelion for the northern-summer case in the model grid.
NORTH_PERIHELION_LS = 71.0
#: Ice deeper than this is not "shallow" for the freeze-thaw layers.
SHALLOW_ICE_M = 1.0
#: Fewer 250 K crossings a year than this counts as none.
MIN_CYCLES_PER_YEAR = 0.5
MAX_CODE = 255
EARTH_DAYS_PER_YEAR = 365.25
MARS_DAYS_PER_YEAR = 686.98


@dataclass(frozen=True)
class OrbitalHistory:
    """Orbital elements against time; time is kyr from J2000 (negative is the past)."""

    time_kyr: np.ndarray
    eccentricity: np.ndarray
    obliquity: np.ndarray  # degrees
    ls_perihelion: np.ndarray  # degrees, solar longitude of perihelion

    def since(self, myr: float) -> OrbitalHistory:
        """Keep the last `myr` million years, oldest first."""
        keep = self.time_kyr >= -1000.0 * myr
        order = np.argsort(self.time_kyr[keep])
        return OrbitalHistory(*(a[keep][order] for a in
                                (self.time_kyr, self.eccentricity, self.obliquity, self.ls_perihelion)))


def load_laskar(path: Path) -> OrbitalHistory:
    """Read an INSOLN/INSOLP file: time (kyr), eccentricity, obliquity (rad), pibar (rad).

    pibar is the longitude of perihelion from the moving equinox; the solar longitude
    of perihelion is pibar + 180 degrees.
    """
    with open(path) as fh:
        text = fh.read().replace("D", "E").replace("d", "e")
    rows = [line.split() for line in text.splitlines() if line.strip()]
    if not rows or any(len(r) != 4 for r in rows):
        raise ValueError(f"{path}: expected 4 columns on every line")
    data = np.array(rows, dtype=float)
    return OrbitalHistory(
        time_kyr=data[:, 0],
        eccentricity=data[:, 1],
        obliquity=np.degrees(data[:, 2]),
        ls_perihelion=(np.degrees(data[:, 3]) + 180.0) % 360.0,
    )


def perihelion_weight(ls_perihelion: float | np.ndarray, eccentricity: float | np.ndarray,
                      reference: float = REFERENCE_ECCENTRICITY) -> np.ndarray:
    """Weight of the northern-summer-perihelion case, from 0 (Ls 251) to 1 (Ls 71).

    Follows the cosine of the angle from Ls 71, scaled by eccentricity, so a circular
    orbit gives an even blend.
    """
    phase = np.cos(np.radians(np.asarray(ls_perihelion, dtype=float) - NORTH_PERIHELION_LS))
    scale = np.asarray(eccentricity, dtype=float) / reference
    return np.clip(0.5 + 0.5 * phase * scale, 0.0, 1.0)


def field_at(grid: np.ndarray, obliquity_axis: np.ndarray, obliquity: float, weight_north: float) -> np.ndarray:
    """Interpolate a (perihelion[251, 71], obliquity, lat) grid to one orbital state."""
    if grid.ndim != 3 or grid.shape[0] != 2 or grid.shape[1] != obliquity_axis.size:
        raise ValueError("grid must have shape (2, n_obliquity, n_lat)")
    o = float(np.clip(obliquity, obliquity_axis[0], obliquity_axis[-1]))
    j = int(np.clip(np.searchsorted(obliquity_axis, o) - 1, 0, obliquity_axis.size - 2))
    f = (o - obliquity_axis[j]) / (obliquity_axis[j + 1] - obliquity_axis[j])
    by_peri = grid[:, j] * (1.0 - f) + grid[:, j + 1] * f
    return by_peri[0] * (1.0 - weight_north) + by_peri[1] * weight_north


def time_fraction(mask: np.ndarray) -> np.ndarray:
    """Fraction of time steps (axis 0) where the mask is true."""
    return np.asarray(mask, dtype=float).mean(axis=0)


def mars_years_per_step(step_kyr: float) -> float:
    """Mars years in a time step given in thousands of Earth years."""
    return step_kyr * 1000.0 * EARTH_DAYS_PER_YEAR / MARS_DAYS_PER_YEAR


def encode_state(z_ice: np.ndarray, cycles: np.ndarray, shallow: float = SHALLOW_ICE_M) -> np.ndarray:
    """Pack ice-table depth and 250 K cycles a year into one byte per latitude.

    0 means no ice within ``shallow`` metres; 1 shallow ice that stays below 250 K;
    2 + n shallow ice with n warming crossings of 250 K a year (n capped at 253).
    """
    z = np.asarray(z_ice, dtype=float)
    c = np.nan_to_num(np.asarray(cycles, dtype=float), nan=0.0)
    ice = np.isfinite(z) & (z <= shallow)
    n = np.where(c >= MIN_CYCLES_PER_YEAR, np.minimum(np.rint(c), MAX_CODE - 2), 0)
    code = np.where(ice, np.where(n > 0, 2 + n, 1), 0)
    return code.astype(np.uint8)


def decode_state(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of encode_state: (shallow ice mask, cycles a year)."""
    c = np.asarray(codes, dtype=int)
    return c > 0, np.where(c >= 2, c - 2, 0)


def follow_history(history: OrbitalHistory, obliquity_axis: np.ndarray, z_grid: np.ndarray,
                   cycles_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ice-table depth and 250 K crossings a year at each time step, shape (time, lat).

    ``z_grid`` and ``cycles_grid`` have shape (perihelion [251, 71], obliquity, lat); missing
    ice-table depths should already be replaced by a large depth.
    """
    w = perihelion_weight(history.ls_perihelion, history.eccentricity)
    z = np.array([field_at(z_grid, obliquity_axis, o, wi) for o, wi in zip(history.obliquity, w, strict=True)])
    c = np.array([field_at(cycles_grid, obliquity_axis, o, wi) for o, wi in zip(history.obliquity, w, strict=True)])
    return z, c
