"""How much relief does sublimation alone leave over buried dirty ice, and how fast?

Ice under a dry lag loses vapour through the lag, so its surface sinks at k / L for a lag of thickness L. The
dust the ice held stays behind and thickens the lag, which slows the loss. Where the lag starts thinner (over
a crack or a trough) more ice is lost before the lag catches up, so the ground ends lower there. With c metres
of lag made per metre of dirty ice consumed:

    L(t) = sqrt(L0^2 + 2 c k t),   lowering = (1 - c) (L - L0) / c,   relief -> (1 - c) / c * (L_thick - L_thin)

The relief stops growing: its limit depends only on the dust content and the first difference in lag thickness.
This script gives the lag contrast that the measured relief of brain coral needs, the time to reach it, and the
mean lowering that comes with it.

    python site/scripts/sublimation_relief.py

Writes site/public/data/heave/sublimation_relief.json. Needs numpy and scipy.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from scipy.optimize import brentq

OUT = Path(__file__).resolve().parents[1] / "public" / "data" / "heave" / "sublimation_relief.json"
YEAR_S = 3.156e7
# Vapour through a porous lag at about 210 K: free-gas diffusivity at 600 Pa (m2/s), porosity, tortuosity,
# saturation vapour density less the air's (kg/m3), ice density. Each is uncertain by a factor of a few.
DIFFUSIVITY = 3.0e-4
POROSITY = 0.4
TORTUOSITY = 3.0
VAPOUR_DIFFERENCE = 5.0e-6
ICE_DENSITY = 920.0


def lag_per_metre(dust_share: float, porosity: float) -> float:
    """Metres of lag left per metre of dirty ice consumed."""
    if not 0 <= dust_share < 1 - porosity:
        raise ValueError(f"dust share must be between 0 and {1 - porosity:g} (more is soil with ice in its pores), got {dust_share}")
    return dust_share / (1 - porosity)


def loss_coefficient(diffusivity: float, porosity: float, tortuosity: float, vapour_difference: float, ice_density: float) -> float:
    """k in (sinking rate) = k / (lag thickness), m2/s: Fick's law through the lag."""
    if min(diffusivity, porosity, tortuosity, vapour_difference, ice_density) <= 0:
        raise ValueError("every quantity must be positive")
    return diffusivity * porosity / tortuosity * vapour_difference / ice_density


def _check(l0: float, c: float, k: float, t: float) -> None:
    if l0 <= 0:
        raise ValueError(f"the first lag must have some thickness, got {l0}")
    if not 0 <= c < 1 or k <= 0 or t < 0:
        raise ValueError("lag per metre must be in [0, 1), k positive and time not negative")


def lag_thickness(l0: float, c: float, k: float, t: float) -> float:
    """Lag thickness after time t."""
    _check(l0, c, k, t)
    return math.sqrt(l0 * l0 + 2 * c * k * t)


def lowering(l0: float, c: float, k: float, t: float) -> float:
    """How far the ground surface has sunk after time t."""
    _check(l0, c, k, t)
    if c == 0:
        return k * t / l0
    return (1 - c) * (lag_thickness(l0, c, k, t) - l0) / c


def relief(thin: float, thick: float, c: float, k: float, t: float) -> float:
    """Height of ground that began under the thick lag above ground that began under the thin one."""
    if thick < thin:
        raise ValueError("the second lag must be the thicker one")
    return lowering(thin, c, k, t) - lowering(thick, c, k, t)


def relief_limit(thin: float, thick: float, c: float) -> float:
    """Relief after unlimited time."""
    if not 0 < c < 1:
        raise ValueError("clean ice has no limit; lag per metre must be in (0, 1)")
    return (1 - c) / c * (thick - thin)


def lag_contrast_for(relief_m: float, c: float) -> float:
    """First difference in lag thickness that ends as a given relief."""
    if relief_m < 0 or not 0 < c < 1:
        raise ValueError("relief must not be negative and lag per metre in (0, 1)")
    return relief_m * c / (1 - c)


def time_to_share(thin: float, thick: float, c: float, k: float, share: float) -> float:
    """Time (s) at which the relief reaches a share of its limit."""
    if not 0 < share < 1:
        raise ValueError("share must be between 0 and 1")
    target = share * relief_limit(thin, thick, c)
    high = 1.0
    while relief(thin, thick, c, k, high) < target:
        high *= 4
    return float(brentq(lambda t: relief(thin, thick, c, k, t) - target, 0.0, high, xtol=1e-6 * high))


def build(relief_m: float, thin: float, dust_shares: list[float], k: float) -> dict[str, Any]:
    """The lag contrast, time and mean lowering that go with the measured relief, per dust content."""
    rows = []
    for dust in dust_shares:
        c = lag_per_metre(dust, POROSITY)
        contrast = lag_contrast_for(relief_m, c)
        thick = thin + contrast
        t90 = time_to_share(thin, thick, c, k, 0.9)
        rows.append({
            "dust_share": dust,
            "lag_per_metre": round(c, 3),
            "lag_contrast_m": round(contrast, 2),
            "years_to_90_percent": round(t90 / YEAR_S, -3),
            "lowering_of_low_ground_m": round(lowering(thin, c, k, t90), 2),
            "lowering_of_high_ground_m": round(lowering(thick, c, k, t90), 2),
            "lag_then_m": [round(lag_thickness(thin, c, k, t90), 2), round(lag_thickness(thick, c, k, t90), 2)],
        })
    return {
        "note": "Relief left by sublimation of dirty ice under a lag that starts uneven; closed form, lag-limited vapour loss.",
        "relief_m": relief_m,
        "thin_lag_m": thin,
        "loss_coefficient_m2_s": k,
        "sinking_under_1_m_of_lag_m_per_Myr": round(k / 1.0 * YEAR_S * 1e6, 2),
        "cases": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--relief", type=float, default=1.36, help="measured relief of brain coral, m")
    parser.add_argument("--thin-lag", type=float, default=0.05, help="first lag over the low ground, m")
    parser.add_argument("--dust", type=float, nargs="+", default=[0.03, 0.1, 0.2, 0.3, 0.45], help="dust share of the ice by volume")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if not 0 < args.relief < 100:
        parser.error("relief must be between 0 and 100 m")
    if not 0 < args.thin_lag < 10:
        parser.error("the thin lag must be between 0 and 10 m")
    k = loss_coefficient(DIFFUSIVITY, POROSITY, TORTUOSITY, VAPOUR_DIFFERENCE, ICE_DENSITY)
    try:
        result = build(args.relief, args.thin_lag, args.dust, k)
    except ValueError as err:
        parser.error(str(err))
    with args.out.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    for row in result["cases"]:
        print(row)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
