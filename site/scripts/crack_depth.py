"""How deep do thermal contraction cracks reach in ice-cemented ground, by obliquity and ice depth?

Sorting by freeze and thaw cannot set the 20 m cells of brain coral (freeze_depth.py). Contraction cracking
needs no thaw: frozen ground that cools wants to shrink, cannot, and goes into tension. This script

1. runs the thermal model of Mars-Liquid-Water-Climatology with ice-cemented ground below a dry layer and takes
   the yearly mean and the annual swing of temperature at every depth;
2. integrates the stress of a Maxwell viscoelastic solid held at zero horizontal strain (Mellon 1997),

       d(sigma)/dt = -E / (1 - nu) * (alpha dT/dt + creep(sigma, T)),

   with the stiffness, expansion and ice flow law of Mellon et al. (2008), Tables 2 and 3;
3. finds the depth to which tension exceeds the strength of frozen soil (2 and 3 MPa);
4. turns that depth into a polygon size with spacing = 3 to 4 crack depths (Lachenbruch 1962).

How far a crack runs below the tensile zone is not computed: an edge-crack criterion with the toughness of ice
does not stop a crack within the 30 m of the grid, so it sets no limit. El-Maarry et al. (2010) use an energy
criterion and get 6 to 7.5 m at 60 N today, where this script's tensile zone is 6.6 to 8.4 m.

    python site/scripts/crack_depth.py --climate /path/to/Mars-Liquid-Water-Climatology

Writes site/public/data/heave/crack_depth.json. Needs numpy and scipy. About 15 minutes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

OUT = Path(__file__).resolve().parents[1] / "public" / "data" / "heave" / "crack_depth.json"
MARS_YEAR_S = 5.9355e7
GAS_CONSTANT = 8.314462
STEPS_PER_YEAR = 720
# Tensile strength of frozen soil, Pa (Mellon 1997).
STRENGTH_PA = (2.0e6, 3.0e6)
DENSITY = 1800.0
GRAVITY = 3.71
SPACING_PER_CRACK_DEPTH = (3.0, 4.0)
# Published for today's Mars: crack reach at 2 and 3 MPa (El-Maarry et al. 2010, from Mellon 1997's stresses).
PUBLISHED_CRACK_DEPTH_M = {"45": (2.0, 3.5), "60": (6.0, 7.5)}

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Rheology:
    """Stiffness, expansion and creep of the ground. A regime is (T from, T to, A, n, Q) for A sigma^n exp(-Q / RT)."""

    youngs: Callable[[Array], Array]
    expansion: Callable[[Array], Array]
    poisson: float
    regimes: tuple[tuple[float, float, float, float, float], ...]


def icy_soil() -> Rheology:
    """Ice-rich soil of Mellon et al. (2008): Table 3 with the flow law of polycrystalline ice, Table 2."""
    return Rheology(
        youngs=lambda t: 2.339e10 - 6.48e7 * t,
        expansion=lambda t: 1.11e-7 * t - 1.42e-6,
        poisson=0.4,
        regimes=((234.0, 400.0, 10**-12.2, 4.0, 91e3), (195.0, 234.0, 10**-18.9, 4.0, 61e3), (0.0, 195.0, 10**-39.8, 6.0, 39e3)),
    )


def elastic(base: Rheology) -> Rheology:
    """The same ground without creep: the upper bound on stress."""
    return Rheology(base.youngs, base.expansion, base.poisson, ())


def creep_rate(stress: Array, temperature: Array, rheology: Rheology) -> Array:
    """Horizontal creep strain rate under equal horizontal stress: half the flow law's rate, with the stress's sign."""
    rate = np.zeros_like(stress, dtype=float)
    for low, high, a, n, q in rheology.regimes:
        here = (temperature >= low) & (temperature < high)
        if np.any(here):
            s = stress[here]
            rate[here] = 0.5 * a * np.abs(s) ** (n - 1) * s * np.exp(-q / (GAS_CONSTANT * temperature[here]))
    return rate


def stress_history(mean: Array, amplitude: Array, lag: Array, rheology: Rheology, years: int = 6) -> Array:
    """Stress (Pa, tension positive) at each depth through `years` of a sinusoidal temperature, from zero at the start.

    Returns an array (depths, years * STEPS_PER_YEAR + 1). Before any fracture each depth only knows its own temperature.
    """
    mean, amplitude, lag = (np.asarray(v, dtype=float) for v in (mean, amplitude, lag))
    if not (mean.shape == amplitude.shape == lag.shape and mean.ndim == 1):
        raise ValueError("mean, amplitude and lag must be one-dimensional and of the same shape")
    if np.any(amplitude < 0):
        raise ValueError("amplitude must not be negative")
    if np.any(mean - amplitude < 30) or np.any(mean + amplitude > 400):
        raise ValueError("temperature must stay between 30 and 400 K")
    if years < 1:
        raise ValueError("need at least one year")
    omega = 2 * math.pi / MARS_YEAR_S

    def rhs(t: float, s: Array) -> Array:
        temp = mean + amplitude * np.cos(omega * t - lag)
        rate = -amplitude * omega * np.sin(omega * t - lag)
        modulus = rheology.youngs(temp) / (1 - rheology.poisson)
        return -modulus * (rheology.expansion(temp) * rate + creep_rate(s, temp, rheology))

    times = np.linspace(0, years * MARS_YEAR_S, years * STEPS_PER_YEAR + 1)
    out = solve_ivp(rhs, (0, times[-1]), np.zeros(mean.size), t_eval=times, method="LSODA", rtol=1e-6, atol=1.0, max_step=MARS_YEAR_S / 200)
    if not out.success:
        raise RuntimeError(f"stress integration failed: {out.message}")
    return out.y


def tensile_zone(z: Array, stress: Array, strength: float) -> float:
    """Deepest depth at which the stress reaches the strength; 0 when it never does."""
    above = np.nonzero(np.asarray(stress) >= strength)[0]
    if above.size == 0:
        return 0.0
    k = int(above[-1])
    if k + 1 >= len(z):
        return float(z[k])
    s0, s1 = float(stress[k]), float(stress[k + 1])
    return float(z[k] + (z[k + 1] - z[k]) * (s0 - strength) / (s0 - s1)) if s0 > s1 else float(z[k])


def overburden(z: Array, poisson: float) -> Array:
    """Horizontal compression from the weight above, Pa (negative)."""
    return -DENSITY * GRAVITY * z * poisson / (1 - poisson)


def column_result(z: Array, mean: Array, amplitude: Array, ice_depth: float, skin: float, rheology: Rheology) -> dict[str, Any]:
    """Peak stress by depth in the ice-cemented ground of one column, and the cracks it allows."""
    icy = z >= ice_depth
    zi = z[icy]
    lag = (zi - zi[0]) / skin
    history = stress_history(mean[icy], amplitude[icy], lag, rheology)
    last = history[:, -STEPS_PER_YEAR:] + overburden(zi, rheology.poisson)[:, None]
    row: dict[str, Any] = {
        "peak_stress_MPa": round(float(last.max()) / 1e6, 3),
        "depth_of_peak_m": round(float(zi[int(np.argmax(last.max(axis=1)))]), 3),
        "swing_at_ice_table_K": round(float(amplitude[icy][0]), 2),
        "mean_at_ice_table_K": round(float(mean[icy][0]), 1),
        "profile": {"z_m": [round(float(v), 3) for v in zi], "peak_MPa": [round(float(v) / 1e6, 3) for v in last.max(axis=1)]},
        "cracks": [],
    }
    for strength in STRENGTH_PA:
        zone = tensile_zone(zi, last.max(axis=1), strength)
        row["cracks"].append({"strength_MPa": strength / 1e6, "tensile_zone_m": round(zone, 2), "spacing_m": [round(zone * f, 1) for f in SPACING_PER_CRACK_DEPTH]})
    return row


def run(climate: Path, latitudes: list[float], obliquities: list[float], ice_depths: list[float], years: int,
        albedo: float = 0.25, inertia: float = 250.0) -> dict[str, Any]:
    """Thermal runs and stress for every latitude, obliquity and ice depth."""
    sys.path.insert(0, str(climate / "src"))
    from marsclimate.orbit import Orbit
    from marsclimate.thermal import (
        RHOC_ICE,
        Column,
        make_grid,
        run_model,
    )

    lat = np.repeat(latitudes, len(ice_depths)).astype(float)
    ice = np.tile(ice_depths, len(latitudes)).astype(float)
    grid = make_grid(48, 0.002, 30.0)
    cases = []
    for obliquity in obliquities:
        col = Column(latitude_deg=lat, ice_depth=ice, albedo=albedo, thermal_inertia=inertia)
        res = run_model(Orbit(obliquity=obliquity), col, years=years, grid=grid)
        skin = math.sqrt((col.ice_thermal_inertia**2 / RHOC_ICE) / RHOC_ICE * MARS_YEAR_S / math.pi)
        for j in range(lat.size):
            # Below the daily wave the yearly peak minus the yearly mean is the annual swing.
            amplitude = res.t_max[:, j] - res.t_mean[:, j]
            for name, rheology in (("ice flow law", icy_soil()), ("no creep", elastic(icy_soil()))):
                row = column_result(res.depth, res.t_mean[:, j], amplitude, float(ice[j]), skin, rheology)
                row.update({"latitude": float(lat[j]), "obliquity": float(obliquity), "ice_depth_m": float(ice[j]), "rheology": name})
                cases.append(row)
            print(f"obliquity {obliquity:g} lat {lat[j]:g} ice {ice[j]:g} m: {cases[-2]['peak_stress_MPa']} MPa, tensile to {[c['tensile_zone_m'] for c in cases[-2]['cracks']]} m", flush=True)
    return {
        "note": "Thermal contraction stress and crack depth in ice-cemented ground under a dry layer; Maxwell solid, Mellon et al. (2008) rheology.",
        "annual_skin_depth_m": round(skin, 2),
        "albedo": albedo,
        "thermal_inertia": inertia,
        "strength_MPa": [s / 1e6 for s in STRENGTH_PA],
        "spacing_per_crack_depth": list(SPACING_PER_CRACK_DEPTH),
        "published_crack_depth_m": PUBLISHED_CRACK_DEPTH_M,
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--climate", type=Path, required=True, help="checkout of Mars-Liquid-Water-Climatology")
    parser.add_argument("--latitudes", type=float, nargs="+", default=[40.0, 45.0, 60.0])
    parser.add_argument("--obliquities", type=float, nargs="+", default=[15.0, 25.19, 35.0, 45.0])
    parser.add_argument("--ice-depths", type=float, nargs="+", default=[0.05, 0.2, 1.0], help="depth of the ice table, m")
    parser.add_argument("--years", type=int, default=6, help="Mars years the thermal model runs")
    parser.add_argument("--albedo", type=float, default=0.25, help="albedo of the surface")
    parser.add_argument("--inertia", type=float, default=250.0, help="thermal inertia of the dry layer, J m-2 K-1 s-1/2")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if not (args.climate / "src" / "marsclimate").is_dir():
        parser.error(f"{args.climate} is not a checkout of Mars-Liquid-Water-Climatology")
    if any(abs(v) > 85 for v in args.latitudes):
        parser.error("latitudes must be within 85 degrees of the equator")
    if any(not 0 <= v <= 60 for v in args.obliquities):
        parser.error("obliquities must be between 0 and 60 degrees")
    if any(not 0 < v <= 10 for v in args.ice_depths):
        parser.error("ice depths must be between 0 and 10 m")
    if not (0 <= args.albedo <= 1 and 20 <= args.inertia <= 2500):
        parser.error("albedo must be within 0 to 1 and thermal inertia within 20 to 2500")
    if not 2 <= args.years <= 40:
        parser.error("years must be between 2 and 40")
    result = run(args.climate, args.latitudes, args.obliquities, args.ice_depths, args.years, args.albedo, args.inertia)
    with args.out.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
