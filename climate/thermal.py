"""One-dimensional implicit heat-conduction model for the Martian subsurface.

The model follows the standard formulation used for Mars ground-ice studies
(e.g. Kieffer 2013; Schorghofer & Aharonson 2005): a column of regolith with an
optional ice-cemented layer below ``ice_depth``, a radiative surface boundary,
seasonal CO2 frost and a zero-flux lower boundary.  It is vectorised over
columns so a whole latitude x obliquity grid runs in one pass.

Simplifications (documented so results are read correctly):
* no atmospheric attenuation of sunlight; down-welling IR is 4% of noon insolation;
* flat, unobstructed surface; no slopes;
* no latent heat of H2O at the ice table (buried ice sublimates slowly, so this is small);
* backward-Euler time stepping with a linearised radiation term.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from climate.ice import saturation_density
from climate.orbit import SOL_SECONDS, YEAR_SOLS, Orbit, cos_zenith, solar_declination

SIGMA = 5.670374e-8
LATENT_CO2 = 5.9e5  # J kg-1
RHOC_DRY = 1.2e6  # volumetric heat capacity of dry regolith, J m-3 K-1
RHOC_ICE = 2.0e6  # ice-cemented regolith


def make_grid(n: int = 40, z_top: float = 0.002, z_bottom: float = 12.0) -> NDArray[np.float64]:
    """Geometrically stretched node depths [m] from ``z_top`` to ``z_bottom``."""
    return np.geomspace(z_top, z_bottom, n)


def solve_tridiagonal(
    a: NDArray[np.float64], b: NDArray[np.float64], c: NDArray[np.float64], d: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Thomas algorithm along axis 0, vectorised over trailing axes.

    ``a`` is the sub-diagonal (a[0] unused), ``b`` the diagonal, ``c`` the
    super-diagonal (c[-1] unused).
    """
    n = b.shape[0]
    cp = np.empty_like(b)
    dp = np.empty_like(b)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        den = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / den
        dp[i] = (d[i] - a[i] * dp[i - 1]) / den
    x = np.empty_like(b)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


@dataclass
class Column:
    """Surface and subsurface properties for a set of columns (one per latitude)."""

    latitude_deg: NDArray[np.float64]
    albedo: float | NDArray[np.float64] = 0.25  # scalar or one value per column
    thermal_inertia: float | NDArray[np.float64] = 250.0  # scalar or one value per column
    ice_depth: NDArray[np.float64] | None = None  # m; NaN or None = no ice in column
    ice_thermal_inertia: float = 2000.0
    emissivity: float = 0.95
    frost_albedo: float = 0.6
    t_co2: float = 147.0  # CO2 frost point at ~600 Pa

    def __post_init__(self) -> None:
        self.latitude_deg = np.atleast_1d(np.asarray(self.latitude_deg, dtype=float))
        if np.any(np.abs(self.latitude_deg) > 90):
            raise ValueError("latitude must be within [-90, 90]")
        shape = self.latitude_deg.shape
        try:
            self.albedo = np.broadcast_to(np.asarray(self.albedo, dtype=float), shape).copy()
            self.thermal_inertia = np.broadcast_to(np.asarray(self.thermal_inertia, dtype=float), shape).copy()
        except ValueError as err:
            raise ValueError("albedo and thermal_inertia must be scalars or match latitude_deg") from err
        if np.any(self.thermal_inertia <= 0) or self.ice_thermal_inertia <= 0:
            raise ValueError("thermal inertia must be positive")
        if np.any((self.albedo < 0) | (self.albedo > 1)):
            raise ValueError("albedo must be within [0, 1]")
        if self.ice_depth is not None:
            self.ice_depth = np.broadcast_to(np.asarray(self.ice_depth, dtype=float), self.latitude_deg.shape).copy()


@dataclass
class RunResult:
    """Statistics over the final simulated Mars year."""

    depth: NDArray[np.float64]  # node depths incl. surface (n+1,)
    surface_min: NDArray[np.float64]
    surface_max: NDArray[np.float64]
    surface_mean: NDArray[np.float64]
    t_max: NDArray[np.float64]  # (n+1, m)
    t_mean: NDArray[np.float64]
    rho_sat_mean: NDArray[np.float64]  # annual-mean saturation vapour density per depth
    probe: dict[str, NDArray[np.float64]] = field(default_factory=dict)


def _properties(col: Column, z: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Conductivity and volumetric heat capacity per node (n+1, m)."""
    m = col.latitude_deg.size
    k_dry = col.thermal_inertia**2 / RHOC_DRY
    k_ice = col.ice_thermal_inertia**2 / RHOC_ICE
    k = np.repeat(k_dry[None, :], z.size, axis=0)
    rhoc = np.full((z.size, m), RHOC_DRY)
    if col.ice_depth is not None:
        icy = z[:, None] >= np.where(np.isnan(col.ice_depth), np.inf, col.ice_depth)[None, :]
        k = np.where(icy, k_ice, k)
        rhoc = np.where(icy, RHOC_ICE, rhoc)
    return k, rhoc


def run_model(
    orbit: Orbit,
    col: Column,
    years: int = 3,
    steps_per_sol: int = 48,
    grid: NDArray[np.float64] | None = None,
    probe_depth: NDArray[np.float64] | None = None,
    thresholds: tuple[float, ...] = (273.0, 250.0),
    equilibrate: bool = True,
) -> RunResult:
    """Integrate the column temperatures and collect last-year statistics.

    ``probe_depth`` (one per column, metres) selects a node at which freeze-thaw
    crossings of each value in ``thresholds`` are counted, together with hours
    spent above each threshold and the daily maximum temperature.

    ``equilibrate``: at the end of every spin-up year each node is shifted so that its annual mean
    equals the surface's. With zero flux at the bottom the annual-mean temperature is the same at
    every depth once the column is in equilibrium, but the deep ground relaxes over tens of Mars
    years, so without the shift it keeps the starting guess. Ported from Mars-Liquid-Water-Climatology
    0.4.0 and checked against Schorghofer's MSIM run to equilibrium (tests/test_thermal.py).
    """
    if years < 1 or steps_per_sol < 4:
        raise ValueError("need at least one year and four steps per sol")
    z_sub = make_grid() if grid is None else np.asarray(grid, dtype=float)
    z = np.concatenate([[0.0], z_sub])
    n1 = z.size
    lat = np.radians(col.latitude_deg)
    m = lat.size
    k, rhoc = _properties(col, z)

    # control-volume thickness and inter-node conductance
    h = np.diff(z)  # (n,)
    k_half = 2 * k[:-1] * k[1:] / (k[:-1] + k[1:])  # harmonic mean (n, m)
    cond = k_half / h[:, None]
    vol = np.empty(n1)
    vol[0] = h[0] / 2
    vol[1:-1] = (h[:-1] + h[1:]) / 2
    vol[-1] = h[-1] / 2
    dt = SOL_SECONDS / steps_per_sol
    cap = rhoc * vol[:, None] / dt  # (n1, m)

    # tridiagonal coefficients (constant except surface diagonal)
    a = np.zeros((n1, m))
    c = np.zeros((n1, m))
    a[1:] = -cond
    c[:-1] = -cond
    b_base = cap.copy()
    b_base[:-1] += cond
    b_base[1:] += cond

    steps_year = int(round(YEAR_SOLS * steps_per_sol))
    t_all = np.arange(steps_year) * dt
    ls_year = orbit.ls_at(t_all)
    dec_year = solar_declination(ls_year, orbit.obliquity)
    flux_year = orbit.solar_flux(ls_year)

    # initial condition: radiative equilibrium with annual-mean insolation
    hour = 2 * np.pi * (t_all / SOL_SECONDS % 1.0) - np.pi
    mean_abs = np.zeros(m)
    for j in range(0, steps_year, 7):
        mean_abs += flux_year[j] * cos_zenith(lat, dec_year[j], hour[j])
    mean_abs *= (1 - col.albedo) / len(range(0, steps_year, 7))
    temp = np.repeat(np.maximum((mean_abs / (col.emissivity * SIGMA)) ** 0.25, col.t_co2)[None, :], n1, axis=0)
    frost = np.zeros(m)
    eps_sigma = col.emissivity * SIGMA

    nthr = len(thresholds)
    probe_idx: NDArray[np.int64] | None = None
    if probe_depth is not None:
        pdp = np.where(np.isnan(probe_depth), z[-1], probe_depth)
        probe_idx = np.clip(np.searchsorted(z, pdp), 0, n1 - 1)
        cols = np.arange(m)

    def reset_stats() -> dict[str, NDArray[np.float64]]:
        return {
            "smin": np.full(m, np.inf), "smax": np.full(m, -np.inf), "ssum": np.zeros(m),
            "tmax": np.full((n1, m), -np.inf), "tsum": np.zeros((n1, m)), "rsum": np.zeros((n1, m)),
            "ups": np.zeros((nthr, m)), "hours": np.zeros((nthr, m)),
            "daymax": np.full((int(np.ceil(YEAR_SOLS)), m), -np.inf),
        }

    stats = reset_stats()
    for year in range(years):
        last = year == years - 1
        if last:
            stats = reset_stats()
            prev_probe = temp[probe_idx, cols] if probe_idx is not None else None
        year_sum = np.zeros_like(temp)
        for j in range(steps_year):
            flux = flux_year[j]
            mu = cos_zenith(lat, dec_year[j], hour[j])
            mu_noon = cos_zenith(lat, dec_year[j], 0.0)
            albedo = np.where(frost > 0, col.frost_albedo, col.albedo)
            f_in = (1 - albedo) * flux * mu + 0.04 * flux * mu_noon
            t0 = temp[0]
            b = b_base.copy()
            b[0] += 4 * eps_sigma * t0**3
            d = cap * temp
            d[0] += f_in + 3 * eps_sigma * t0**4
            temp = solve_tridiagonal(a, b, c, d)
            # CO2 frost: clamp surface at frost point, track frost mass
            cold = (temp[0] < col.t_co2) | (frost > 0)
            if np.any(cold):
                energy = cap[0] * (temp[0] - col.t_co2) * dt  # J m-2 (negative => condense)
                frost_new = np.where(cold, frost - energy / LATENT_CO2, frost)
                leftover = np.where(cold & (frost_new < 0), -frost_new * LATENT_CO2, 0.0)
                temp[0] = np.where(cold, col.t_co2 + leftover / (cap[0] * dt), temp[0])
                frost = np.where(cold, np.maximum(frost_new, 0.0), frost)
            year_sum += temp
            if last:
                ts = temp[0]
                stats["smin"] = np.minimum(stats["smin"], ts)
                stats["smax"] = np.maximum(stats["smax"], ts)
                stats["ssum"] += ts
                stats["tmax"] = np.maximum(stats["tmax"], temp)
                stats["tsum"] += temp
                stats["rsum"] += saturation_density(temp)
                if probe_idx is not None:
                    tp = temp[probe_idx, cols]
                    for q, thr in enumerate(thresholds):
                        stats["ups"][q] += (prev_probe < thr) & (tp >= thr)
                        stats["hours"][q] += (tp >= thr) * (dt / 3600.0)
                    sol = int(j // steps_per_sol)
                    stats["daymax"][sol] = np.maximum(stats["daymax"][sol], tp)
                    prev_probe = tp
        if equilibrate and not last:
            year_mean = year_sum / steps_year
            temp = temp + (year_mean[0] - year_mean)

    probe: dict[str, NDArray[np.float64]] = {}
    if probe_idx is not None:
        probe = {"cycles": stats["ups"], "hours_above": stats["hours"], "daily_max": stats["daymax"],
                 "depth": z[probe_idx], "thresholds": np.asarray(thresholds)}
    return RunResult(
        depth=z,
        surface_min=stats["smin"],
        surface_max=stats["smax"],
        surface_mean=stats["ssum"] / steps_year,
        t_max=stats["tmax"],
        t_mean=stats["tsum"] / steps_year,
        rho_sat_mean=stats["rsum"] / steps_year,
        probe=probe,
    )
