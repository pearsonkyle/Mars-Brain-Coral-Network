"""Freeze-thaw and ground-ice water maps that account for elevation.

Lower ground has higher surface pressure, more water vapour and a shallower ice table. For each
elevation bin we follow the obliquity history (climate.history) and total the freeze-thaw cycles
and the water held as pore ice in the top metre, then map the totals onto the elevation grid.
"""
from __future__ import annotations

import numpy as np

from climate.history import MIN_CYCLES_PER_YEAR, SHALLOW_ICE_M, OrbitalHistory, follow_history

#: Pore space filled by ice in the top metre (dry soil porosity).
POROSITY = 0.4
#: Ice density [kg m-3].
ICE_DENSITY = 917.0
NO_ICE_DEPTH_M = 10.0


def pore_ice_water_cm(z_ice: np.ndarray, top: float = SHALLOW_ICE_M) -> np.ndarray:
    """Water equivalent [cm] of pore ice between the ice table and ``top`` metres down."""
    z = np.nan_to_num(np.asarray(z_ice, dtype=float), nan=NO_ICE_DEPTH_M)
    thickness = np.clip(top - z, 0.0, top)
    return 100.0 * thickness * POROSITY * ICE_DENSITY / 1000.0


def elevation_totals(history: OrbitalHistory, obliquity_axis: np.ndarray, z_by_elevation: np.ndarray,
                     cycles_grid: np.ndarray, years_per_step: float) -> dict[str, np.ndarray]:
    """Totals over the history for each elevation bin and latitude.

    z_by_elevation: (perihelion, obliquity, elevation, lat) ice-table depth [m], NaN where none.
    cycles_grid: (perihelion, obliquity, lat) threshold crossings a year for ice at 2 cm.
    Returns cycles (total freeze-thaw cycles), active (share of time cycling) and water_cm
    (time-mean pore-ice water in the top metre), each (elevation, lat).
    """
    n_elev = z_by_elevation.shape[2]
    out = {k: np.zeros((n_elev, z_by_elevation.shape[3])) for k in ("cycles", "active", "water_cm")}
    for k in range(n_elev):
        z_grid = np.nan_to_num(z_by_elevation[:, :, k], nan=NO_ICE_DEPTH_M)
        z, c = follow_history(history, obliquity_axis, z_grid, cycles_grid)
        on = (z <= SHALLOW_ICE_M) & (c >= MIN_CYCLES_PER_YEAR)
        out["cycles"][k] = np.where(on, c, 0.0).sum(axis=0) * years_per_step
        out["active"][k] = on.mean(axis=0)
        out["water_cm"][k] = pore_ice_water_cm(z).mean(axis=0)
    return out


def to_map(table: np.ndarray, elevation_axis: np.ndarray, lat_axis: np.ndarray, elevation: np.ndarray,
           map_lat: np.ndarray) -> np.ndarray:
    """Look up an (elevation, lat) table for every cell of a (lat, lon) elevation map.

    Latitude takes the nearest model latitude; elevation is interpolated linearly and clamped
    to the table's range.
    """
    j = np.abs(lat_axis[None, :] - map_lat[:, None]).argmin(axis=1)
    out = np.empty(elevation.shape)
    for r in range(elevation.shape[0]):
        out[r] = np.interp(elevation[r], elevation_axis, table[:, j[r]])
    return out
