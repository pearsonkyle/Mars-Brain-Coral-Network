"""Could freezing and thawing ever have reached the depth the ridge spacing needs?

The sorting model needs a layer 9 to 15 m thick that freezes and thaws (observables.json). This script takes
the climate model's mean and peak surface temperature at every obliquity (Mars-Liquid-Water-Climatology,
data/results/freeze_thaw_grid.npz) and bounds from above the depth a temperature can reach:

    T(z) <= mean + (peak - mean) exp(-z / skin)

with the annual wave's skin depth. The peak includes the daily swing, which dies within centimetres, so the
bound is generous. It also gives the mean annual temperature that would be needed, and the spacing thermal
contraction cracks give for a crack depth (spacing = 3 to 4 crack depths: Lachenbruch 1962; El-Maarry et al. 2010).

    python site/scripts/freeze_depth.py --climate /path/to/Mars-Liquid-Water-Climatology

Writes site/public/data/heave/freeze_depth.json. Needs numpy.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "public" / "data" / "heave" / "freeze_depth.json"
MARS_YEAR_S = 5.9355e7
# Thermal diffusivity, m2/s: dry regolith and ice-cemented ground (Mellon et al. 2008 use about 1e-6 for the latter).
DIFFUSIVITY = {"dry regolith": 1e-7, "ice-cemented ground": 1e-6}
SPACING_PER_CRACK_DEPTH = (3.0, 4.0)
# Depth thermal contraction cracks can reach at 45 N today, m (El-Maarry et al. 2010, 2 and 3 MPa strength), and at 60 N.
CRACK_DEPTH_M = {"45N": (2.0, 3.5), "60N": (6.0, 7.5)}


def skin_depth(diffusivity: float, period_s: float) -> float:
    """e-folding depth of a temperature wave of a given period."""
    if not (diffusivity > 0 and period_s > 0):
        raise ValueError(f"diffusivity and period must be positive, got {diffusivity} and {period_s}")
    return math.sqrt(diffusivity * period_s / math.pi)


def depth_reached(mean: float, peak: float, threshold: float, skin: float) -> float:
    """Greatest depth at which the damped wave's envelope still reaches a temperature."""
    if mean >= threshold:
        return math.inf
    if peak <= threshold:
        return 0.0
    return skin * math.log((peak - mean) / (threshold - mean))


def mean_needed(depth: float, swing: float, threshold: float, skin: float) -> float:
    """Mean temperature at which a wave of a given surface swing (peak minus mean) reaches a depth."""
    if depth < 0 or swing <= 0:
        raise ValueError(f"depth must not be negative and the swing positive, got {depth} and {swing}")
    return threshold - swing * math.exp(-depth / skin)


def summarise(
    lat: np.ndarray, obliquity: np.ndarray, mean: np.ndarray, peak: np.ndarray, band: tuple[float, float], threshold: float, skin: float
) -> dict[str, Any]:
    """The deepest reach of a temperature over every orbit, obliquity and latitude of a band (both hemispheres)."""
    inside = np.flatnonzero((np.abs(lat) >= band[0]) & (np.abs(lat) <= band[1]))
    best, where = -1.0, (0, 0)
    for p in range(mean.shape[0]):
        for o in range(mean.shape[1]):
            for i in inside:
                if not (np.isfinite(mean[p, o, i]) and np.isfinite(peak[p, o, i])):
                    continue
                d = depth_reached(float(mean[p, o, i]), float(peak[p, o, i]), threshold, skin)
                if d > best:
                    best, where = d, (o, int(i))
    sub_mean, sub_peak = mean[:, :, inside], peak[:, :, inside]
    return {
        "deepest_m": round(best, 3),
        "at": {"lat": float(lat[where[1]]), "obliquity": float(obliquity[where[0]])},
        "warmest_mean_K": round(float(np.nanmax(sub_mean)), 1),
        "largest_swing_K": round(float(np.nanmax(sub_peak - sub_mean)), 1),
    }


def contraction_spacing(crack_depth_m: float, ratio: tuple[float, float]) -> tuple[float, float]:
    """Polygon spacing for a crack depth, from the spacing-to-depth ratios of thermal contraction cracks."""
    if not crack_depth_m > 0:
        raise ValueError(f"crack depth must be positive, got {crack_depth_m}")
    return (crack_depth_m * ratio[0], crack_depth_m * ratio[1])


def main() -> None:
    """Bound the freezing depth over the climate grid and write the JSON."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--climate", type=Path, required=True, help="Mars-Liquid-Water-Climatology checkout")
    parser.add_argument("--lat-min", type=float, default=30.0)
    parser.add_argument("--lat-max", type=float, default=50.0)
    parser.add_argument("--layer-m", type=float, nargs=3, default=[9.4, 11.6, 14.7], help="layer the spacing needs: low, median, high")
    parser.add_argument("--spacing-m", type=float, default=20.0, help="measured ridge spacing")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    grid_path = args.climate / "data" / "results" / "freeze_thaw_grid.npz"
    if not grid_path.is_file():
        parser.error(f"{grid_path} not found")
    if not 0 <= args.lat_min < args.lat_max <= 89:
        parser.error("latitudes must satisfy 0 <= --lat-min < --lat-max <= 89")
    if not all(0 < v < 1000 for v in [*args.layer_m, args.spacing_m]):
        parser.error("layer and spacing must be between 0 and 1000 m")

    with np.load(grid_path) as grid:
        obliquity, mean, peak = grid["obliquity"], grid["surface_mean"], grid["surface_max"]
        thresholds = [float(t) for t in grid["thresholds"]]
    lat = np.arange(-89.0, 89.1, 1.0)  # the axis run_freeze_thaw.py uses
    if lat.size != mean.shape[-1]:
        parser.error(f"the grid has {mean.shape[-1]} latitudes, expected {lat.size}")

    band = (args.lat_min, args.lat_max)
    cases = []
    for ground, kappa in DIFFUSIVITY.items():
        skin = skin_depth(kappa, MARS_YEAR_S)
        for threshold in sorted(thresholds):
            s = summarise(lat, obliquity, mean, peak, band, threshold, skin)
            cases.append(
                {
                    "ground": ground,
                    "skin_depth_m": round(skin, 2),
                    "threshold_K": threshold,
                    **s,
                    "mean_needed_K": {f"{d:g} m": round(mean_needed(d, s["largest_swing_K"], threshold, skin), 1) for d in args.layer_m},
                    "swing_left_at_layer_K": round(s["largest_swing_K"] * math.exp(-args.layer_m[1] / skin), 2),
                }
            )
    depth_for_spacing = (args.spacing_m / SPACING_PER_CRACK_DEPTH[1], args.spacing_m / SPACING_PER_CRACK_DEPTH[0])
    result = {
        "note": "Upper bound on the depth a temperature reaches, from the annual wave's envelope with the full surface swing.",
        "band_deg": list(band),
        "obliquity_deg": [float(obliquity.min()), float(obliquity.max())],
        "layer_needed_m": args.layer_m,
        "cases": cases,
        "thermal_contraction": {
            "spacing_per_crack_depth": list(SPACING_PER_CRACK_DEPTH),
            "crack_depth_for_measured_spacing_m": [round(v, 1) for v in depth_for_spacing],
            "spacing_m": {k: [round(v, 1) for v in (contraction_spacing(d[0], SPACING_PER_CRACK_DEPTH)[0], contraction_spacing(d[1], SPACING_PER_CRACK_DEPTH)[1])] for k, d in CRACK_DEPTH_M.items()},
            "crack_depth_m": {k: list(v) for k, v in CRACK_DEPTH_M.items()},
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        json.dump(result, handle, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
