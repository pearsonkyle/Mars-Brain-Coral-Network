"""Water vapour, equilibrium ice-table depth and freeze-thaw metrics."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

G_MARS = 3.71  # m s-2
RHO_WATER = 1000.0  # kg m-3
R_VAPOR = 461.5  # J kg-1 K-1
M_CO2_OVER_H2O = 44.01 / 18.015

# Column water vapour [precipitable microns] vs obliquity [deg].  Present day ~15 pr-um
# (Smith 2002); higher values follow GCM / thermal-model estimates such as Mischna et al.
# (2003) and Chamberlain & Boynton (2007, their ob35 case: 128 pr-um).  This is an
# assumption of the model and the main source of uncertainty in the ice-table depth.
_OBLIQUITY_TABLE = np.array([15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0])
_COLUMN_TABLE = np.array([2.0, 5.0, 15.0, 40.0, 128.0, 300.0, 600.0])


def saturation_pressure(temperature: ArrayLike) -> NDArray[np.float64]:
    """Saturation vapour pressure over ice [Pa] (Murphy & Koop 2005)."""
    t = np.asarray(temperature, dtype=float)
    return np.exp(9.550426 - 5723.265 / t + 3.53068 * np.log(t) - 0.00728332 * t)


def saturation_density(temperature: ArrayLike) -> NDArray[np.float64]:
    """Saturation vapour density over ice [kg m-3]."""
    t = np.asarray(temperature, dtype=float)
    return saturation_pressure(t) / (R_VAPOR * t)


def water_column_for_obliquity(obliquity_deg: float) -> float:
    """Assumed atmospheric water column [pr-um] for a given obliquity (log-linear interp)."""
    return float(np.exp(np.interp(obliquity_deg, _OBLIQUITY_TABLE, np.log(_COLUMN_TABLE))))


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
