"""Equilibrium ice-table depth against latitude and elevation.

The thermal run does not depend on elevation, so one dry run per orbital case gives the
annual-mean saturation vapour density with depth. The ice table then follows from the
atmospheric vapour density, which scales with surface pressure (water vapour well mixed
near the surface): rho_atm(h) = rho_atm(0) * P(h) / P(0).

Usage: python scripts/run_ice_elevation.py --workers 4
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from climate.elevation import surface_pressure  # noqa: E402
from climate.ice import (  # noqa: E402
    R_VAPOR,
    atmospheric_vapor_pressure,
    equilibrium_ice_depth,
    water_column_for_obliquity,
)
from climate.orbit import Orbit  # noqa: E402
from climate.thermal import Column, run_model  # noqa: E402

OBLIQUITIES = [15, 17.5, 20, 22.5, 25.19, 27.5, 30, 32.5, 35, 37.5, 40, 42.5, 45]
ELEVATIONS_M = np.arange(-8000.0, 12001.0, 1000.0)


def ice_depth_by_elevation(lat: np.ndarray, obliquity: float, ls_peri: float, eccentricity: float,
                           albedo: float, inertia: float, years: int, steps: int,
                           elevations: np.ndarray) -> np.ndarray:
    """Ice-table depth [m], shape (elevation, lat); NaN where no ice is stable in the column."""
    orbit = Orbit(obliquity=obliquity, eccentricity=eccentricity, ls_perihelion=ls_peri)
    dry = run_model(orbit, Column(latitude_deg=lat, albedo=albedo, thermal_inertia=inertia),
                    years=years, steps_per_sol=steps)
    p_v0 = atmospheric_vapor_pressure(water_column_for_obliquity(obliquity))
    scale = surface_pressure(elevations) / surface_pressure(0.0)
    out = np.full((elevations.size, lat.size), np.nan)
    for k, s in enumerate(scale):
        rho_atm = p_v0 * s / (R_VAPOR * dry.surface_mean)
        out[k] = [equilibrium_ice_depth(dry.depth, dry.rho_sat_mean[:, j], rho_atm[j]) for j in range(lat.size)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("climate/results/ice_table_elevation.npz"))
    ap.add_argument("--perihelia", type=float, nargs="+", default=[251.0, 71.0])
    ap.add_argument("--eccentricity", type=float, default=0.0934)
    ap.add_argument("--albedo", type=float, default=0.25)
    ap.add_argument("--inertia", type=float, default=250.0)
    ap.add_argument("--years", type=int, default=4)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    lat = np.arange(-89.0, 89.1, 1.0)
    cases = [(lp, o) for lp in args.perihelia for o in OBLIQUITIES]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(ice_depth_by_elevation, lat, o, lp, args.eccentricity, args.albedo, args.inertia,
                               args.years, args.steps, ELEVATIONS_M) for lp, o in cases]
        results = []
        for (lp, o), f in zip(cases, futures, strict=True):
            results.append(f.result())
            print(f"Lp={lp:5.1f} obliquity={o:5.2f} done at {time.time() - t0:6.1f}s", flush=True)
    z = np.array(results).reshape(len(args.perihelia), len(OBLIQUITIES), ELEVATIONS_M.size, lat.size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, z_ice=z, lat=lat, obliquity=np.array(OBLIQUITIES, dtype=float),
                        ls_perihelion=np.array(args.perihelia), elevation=ELEVATIONS_M,
                        albedo=args.albedo, inertia=args.inertia, eccentricity=args.eccentricity)
    print("saved", args.out)


if __name__ == "__main__":
    main()
