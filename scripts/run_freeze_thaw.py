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


def deepest_above(depth: np.ndarray, t_max: np.ndarray, threshold: float) -> np.ndarray:
    """Deepest node whose annual maximum temperature reaches ``threshold`` (NaN if none)."""
    hot = t_max >= threshold
    idx = np.where(hot.any(axis=0), hot.shape[0] - 1 - np.argmax(hot[::-1], axis=0), -1)
    return np.where(idx >= 0, depth[np.maximum(idx, 0)], np.nan)


def run_case(lat: np.ndarray, obliquity: float, ls_peri: float, eccentricity: float,
             albedo: float, inertia: float, years: int, steps: int) -> dict[str, np.ndarray]:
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


def run_buried(lat: np.ndarray, obliquity: float, ls_peri: float, eccentricity: float, albedo: float,
               inertia: float, years: int, steps: int, depth: float) -> dict[str, np.ndarray]:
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
    ap.add_argument("--albedo", type=float, default=0.25)
    ap.add_argument("--inertia", type=float, default=250.0)
    ap.add_argument("--years", type=int, default=4)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--buried-depth", type=float, default=None,
                    help="instead of the equilibrium ice table, put ice at this fixed depth [m]")
    args = ap.parse_args()
    if args.lat_step <= 0:
        raise SystemExit("--lat-step must be positive")
    if args.buried_depth is not None and not 0 < args.buried_depth < 5:
        raise SystemExit("--buried-depth must be between 0 and 5 m")

    lat = np.arange(-70.0, 70.0 + 1e-9, args.lat_step)
    out: dict[str, list[np.ndarray]] = {}
    for lp in args.perihelia:
        for obl in args.obliquities:
            t0 = time.time()
            if args.buried_depth is None:
                res = run_case(lat, obl, lp, args.eccentricity, args.albedo, args.inertia, args.years, args.steps)
            else:
                res = run_buried(lat, obl, lp, args.eccentricity, args.albedo, args.inertia, args.years,
                                 args.steps, args.buried_depth)
            for key, val in res.items():
                out.setdefault(key, []).append(val)
            print(f"Lp={lp:5.1f} obliquity={obl:5.2f}  {time.time() - t0:5.1f}s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shape = (len(args.perihelia), len(args.obliquities))
    np.savez_compressed(
        args.out,
        lat=lat,
        obliquity=np.array(args.obliquities),
        ls_perihelion=np.array(args.perihelia),
        thresholds=np.array(THRESHOLDS),
        albedo=args.albedo,
        inertia=args.inertia,
        eccentricity=args.eccentricity,
        **{k: np.stack(v).reshape(shape + v[0].shape) for k, v in out.items()},
    )
    print("saved", args.out)


if __name__ == "__main__":
    main()
