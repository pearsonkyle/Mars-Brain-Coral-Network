"""Run the freeze-thaw / ground-ice grid over latitude, obliquity and perihelion.

For each orbital configuration:
1. run a dry column and find the equilibrium ice-table depth from the annual-mean
   vapour density (climate.ice.equilibrium_ice_depth);
2. re-run with an ice-cemented layer at that depth and count, at the ice table,
   the warming crossings of 273 K and 250 K per Mars year (one crossing = one
   freeze-thaw cycle), hours above each threshold and the daily maxima.

Usage: python scripts/run_freeze_thaw.py --out climate/results/freeze_thaw_grid.npz
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from climate.ice import (  # noqa: E402
    R_VAPOR,
    atmospheric_vapor_pressure,
    equilibrium_ice_depth,
    water_column_for_obliquity,
)
from climate.orbit import Orbit  # noqa: E402
from climate.thermal import Column, run_model  # noqa: E402

THRESHOLDS = (273.0, 250.0)
# name -> (thermal inertia [J m-2 K-1 s-1/2], albedo)
SURFACES: dict[str, tuple[float, float]] = {
    "nominal": (250.0, 0.25),
    "dusty": (100.0, 0.28),
    "rocky": (400.0, 0.18),
}


def deepest_above(depth: np.ndarray, t_max: np.ndarray, threshold: float) -> np.ndarray:
    """Deepest node whose annual maximum temperature reaches ``threshold`` (NaN if none)."""
    hot = t_max >= threshold
    idx = np.where(hot.any(axis=0), hot.shape[0] - 1 - np.argmax(hot[::-1], axis=0), -1)
    return np.where(idx >= 0, depth[np.maximum(idx, 0)], np.nan)


def run_case(lat: np.ndarray, obliquity: float, ls_peri: float, eccentricity: float,
             albedo: float | np.ndarray, inertia: float | np.ndarray, years: int,
             steps: int) -> dict[str, np.ndarray]:
    orbit = Orbit(obliquity=obliquity, eccentricity=eccentricity, ls_perihelion=ls_peri)
    dry = run_model(orbit, Column(latitude_deg=lat, albedo=albedo, thermal_inertia=inertia),
                    years=years, steps_per_sol=steps)
    p_v = atmospheric_vapor_pressure(water_column_for_obliquity(obliquity))
    rho_atm = p_v / (R_VAPOR * dry.surface_mean)
    z_eq = np.array([equilibrium_ice_depth(dry.depth, dry.rho_sat_mean[:, j], rho_atm[j])
                     for j in range(lat.size)])
    wet = run_model(orbit, Column(latitude_deg=lat, albedo=albedo, thermal_inertia=inertia, ice_depth=z_eq),
                    years=years, steps_per_sol=steps, probe_depth=z_eq, thresholds=THRESHOLDS)
    has_ice = ~np.isnan(z_eq)
    cycles = np.where(has_ice, wet.probe["cycles"], 0.0)
    hours = np.where(has_ice, wet.probe["hours_above"], 0.0)
    daily = np.where(has_ice[None, :], wet.probe["daily_max"], np.nan)
    return {
        "z_ice": z_eq,
        "cycles": cycles,
        "hours": hours,
        "daily_max_ice": daily,
        "tmax_ice": np.where(has_ice, wet.probe["daily_max"].max(axis=0), np.nan),
        "thaw_depth_273": deepest_above(wet.depth, wet.t_max, 273.0),
        "thaw_depth_250": deepest_above(wet.depth, wet.t_max, 250.0),
        "surface_max": wet.surface_max,
        "surface_mean": wet.surface_mean,
    }


def run_buried(lat: np.ndarray, obliquity: float, ls_peri: float, eccentricity: float,
               albedo: float | np.ndarray, inertia: float | np.ndarray, years: int, steps: int,
               depth: float) -> dict[str, np.ndarray]:
    """Ice deliberately placed at ``depth`` (out of equilibrium, e.g. buried snow/ice-sheet remnant)."""
    orbit = Orbit(obliquity=obliquity, eccentricity=eccentricity, ls_perihelion=ls_peri)
    ice = np.full(lat.shape, depth)
    run = run_model(orbit, Column(latitude_deg=lat, albedo=albedo, thermal_inertia=inertia, ice_depth=ice),
                    years=years, steps_per_sol=steps, probe_depth=ice, thresholds=THRESHOLDS)
    return {
        "cycles": run.probe["cycles"],
        "hours": run.probe["hours_above"],
        "daily_max_ice": run.probe["daily_max"],
        "tmax_ice": run.probe["daily_max"].max(axis=0),
        "probe_depth": run.probe["depth"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("climate/results/freeze_thaw_grid.npz"))
    ap.add_argument("--lat-step", type=float, default=1.0)
    ap.add_argument("--obliquities", type=float, nargs="+", default=[15, 20, 25.19, 30, 35, 40, 45])
    ap.add_argument("--perihelia", type=float, nargs="+", default=[251.0, 71.0])
    ap.add_argument("--eccentricity", type=float, default=0.0934)
    ap.add_argument("--surfaces", nargs="+", default=["nominal"], choices=sorted(SURFACES),
                    help="surface types to run side by side (thermal inertia, albedo)")
    ap.add_argument("--lat-min", type=float, default=-70.0)
    ap.add_argument("--lat-max", type=float, default=70.0)
    ap.add_argument("--years", type=int, default=4)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--workers", type=int, default=1, help="parallel processes, one orbital case each")
    ap.add_argument("--buried-depth", type=float, default=None,
                    help="instead of the equilibrium ice table, put ice at this fixed depth [m]")
    args = ap.parse_args()
    if args.lat_step <= 0:
        raise SystemExit("--lat-step must be positive")
    if args.buried_depth is not None and not 0 < args.buried_depth < 5:
        raise SystemExit("--buried-depth must be between 0 and 5 m")

    if not -90 <= args.lat_min < args.lat_max <= 90:
        raise SystemExit("need -90 <= --lat-min < --lat-max <= 90")
    lat1 = np.arange(args.lat_min, args.lat_max + 1e-9, args.lat_step)
    nsurf = len(args.surfaces)
    lat = np.tile(lat1, nsurf)
    inertia = np.repeat([SURFACES[n][0] for n in args.surfaces], lat1.size)
    albedo = np.repeat([SURFACES[n][1] for n in args.surfaces], lat1.size)
    cases = [(lp, obl) for lp in args.perihelia for obl in args.obliquities]
    common = (args.eccentricity, albedo, inertia, args.years, args.steps)

    def submit(pool: ProcessPoolExecutor, lp: float, obl: float) -> Future:
        if args.buried_depth is None:
            return pool.submit(run_case, lat, obl, lp, *common)
        return pool.submit(run_buried, lat, obl, lp, *common, args.buried_depth)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [submit(pool, lp, obl) for lp, obl in cases]
        results = []
        for (lp, obl), fut in zip(cases, futures, strict=True):
            results.append(fut.result())
            print(f"Lp={lp:5.1f} obliquity={obl:5.2f}  done at {time.time() - t0:6.1f}s", flush=True)
    out: dict[str, list[np.ndarray]] = {}
    for res in results:
        for key, val in res.items():
            out.setdefault(key, []).append(val)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shape = (len(args.perihelia), len(args.obliquities))

    def unflatten(v: np.ndarray) -> np.ndarray:
        """(..., nsurf*nlat) -> (..., nsurf, nlat); a single surface keeps the old layout."""
        if nsurf == 1:
            return v
        return v.reshape(v.shape[:-1] + (nsurf, lat1.size))

    np.savez_compressed(
        args.out,
        lat=lat1,
        surfaces=np.array(args.surfaces),
        surface_inertia=np.array([SURFACES[n][0] for n in args.surfaces]),
        surface_albedo=np.array([SURFACES[n][1] for n in args.surfaces]),
        obliquity=np.array(args.obliquities),
        ls_perihelion=np.array(args.perihelia),
        thresholds=np.array(THRESHOLDS),
        eccentricity=args.eccentricity,
        **{k: unflatten(np.stack(v).reshape(shape + v[0].shape)) for k, v in out.items()},
    )
    print("saved", args.out)


if __name__ == "__main__":
    main()
