"""Water vapour, equilibrium ice-table depth and freeze-thaw metrics."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

G_MARS = 3.71  # m s-2
RHO_WATER = 1000.0  # kg m-3
R_VAPOR = 461.5  # J kg-1 K-1
M_CO2_OVER_H2O = 44.01 / 18.015

# Column water vapour [precipitable microns] vs obliquity [deg]: the main control on the ice-table depth.
# "cb2007" (default): Chamberlain & Boynton (2007, JGR 112, E06009) Table 2, rows ob10-ob45 (zero
#   eccentricity), with their present-orbit value (14.1 pr-um, "present_best") at 25.19 deg in place of ob25.
#   It peaks at 35 deg and falls at 40-45 deg as the polar source shrinks.
# "wet": the earlier assumption (present ~15 pr-um, Smith 2002; rising to 600 pr-um at 45 deg), kept as a
#   sensitivity case. At 40-45 deg it is 3-6 times C&B and makes ice stable at every latitude.
HUMIDITY_TABLES: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {
    "cb2007": (np.array([10.0, 15.0, 20.0, 25.19, 30.0, 35.0, 40.0, 45.0]),
               np.array([0.0087, 0.33, 4.0, 14.1, 100.0, 128.0, 110.0, 94.0])),
    "wet": (np.array([15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0]),
            np.array([2.0, 5.0, 15.0, 40.0, 128.0, 300.0, 600.0])),
}
DEFAULT_HUMIDITY = "cb2007"


def saturation_pressure(temperature: ArrayLike) -> NDArray[np.float64]:
    """Saturation vapour pressure over ice [Pa] (Murphy & Koop 2005)."""
    t = np.asarray(temperature, dtype=float)
    return np.exp(9.550426 - 5723.265 / t + 3.53068 * np.log(t) - 0.00728332 * t)


def saturation_density(temperature: ArrayLike) -> NDArray[np.float64]:
    """Saturation vapour density over ice [kg m-3]."""
    t = np.asarray(temperature, dtype=float)
    return saturation_pressure(t) / (R_VAPOR * t)


def water_column_for_obliquity(obliquity_deg: float, humidity: str = DEFAULT_HUMIDITY) -> float:
    """Assumed atmospheric water column [pr-um] for a given obliquity (log-linear interp, clamped at the ends).

    ``humidity`` names a table in ``HUMIDITY_TABLES``.
    """
    if humidity not in HUMIDITY_TABLES:
        raise ValueError(f"unknown humidity table {humidity!r}; choose from {sorted(HUMIDITY_TABLES)}")
    obl, column = HUMIDITY_TABLES[humidity]
    return float(np.exp(np.interp(obliquity_deg, obl, np.log(column))))


def atmospheric_vapor_pressure(column_pr_um: float) -> float:
    """Near-surface H2O partial pressure [Pa] for a well-mixed column of ``column_pr_um``."""
    if column_pr_um < 0:
        raise ValueError("water column must be non-negative")
    return column_pr_um * 1e-6 * RHO_WATER * G_MARS * M_CO2_OVER_H2O


def equilibrium_ice_depth(
    depth: NDArray[np.float64], rho_sat_mean: NDArray[np.float64], rho_atm: float
) -> float:
    """Shallowest depth where annual-mean saturation vapour density drops to ``rho_atm``.

    Returns 0 if ice is stable at the surface, NaN if it is stable nowhere in the column.
    Linear interpolation between grid depths (Schorghofer & Aharonson 2005 criterion).
    """
    below = np.nonzero(rho_sat_mean <= rho_atm)[0]
    if below.size == 0:
        return float("nan")
    k = int(below[0])
    if k == 0:
        return 0.0
    r0, r1 = rho_sat_mean[k - 1], rho_sat_mean[k]
    frac = (r0 - rho_atm) / (r0 - r1)
    return float(depth[k - 1] + frac * (depth[k] - depth[k - 1]))


def count_crossings(
    temperature: NDArray[np.float64], threshold: float
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Count upward and downward crossings of ``threshold`` along axis 0 (time)."""
    above = temperature >= threshold
    change = np.diff(above.astype(np.int8), axis=0)
    return (change == 1).sum(axis=0), (change == -1).sum(axis=0)
