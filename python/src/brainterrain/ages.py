"""Crater retention ages of brain coral surfaces, through the crater component (marscrater).

The counts are Morgan et al. (2025) Table 1, carried in story.json; the ages are recomputed here with
Poisson statistics (Michael et al. 2016), Hartmann & Daubar (2016) production and Michael (2013) chronology.
"""

from __future__ import annotations

from typing import Any

from brainterrain.components import require


def poisson_age(
    n: int, d_min_m: float, d_max_m: float, area_km2: float
) -> tuple[float, float, float]:
    """Median and 1-sigma bounds (Ma) for n craters with d_min_m <= D < d_max_m on area_km2."""
    if n < 0 or not 0 < d_min_m < d_max_m or area_km2 <= 0:
        raise ValueError("need n >= 0, 0 < d_min_m < d_max_m and a positive area")
    chron = require("craters", "chronology")
    r = chron.poisson_age(n, d_min_m, d_max_m, area_km2)
    return r.median_ma, r.lower_ma, r.upper_ma


def recompute_fresh_ages(story: dict[str, Any]) -> list[dict[str, Any]]:
    """Every fresh-crater count of Morgan et al. (2025) with its published age and ours side by side."""
    out = []
    for row in story["morgan2025_fresh"]:
        med, lo, hi = poisson_age(
            int(row["n"]), row["d_min_m"], row["d_max_m"], row["area_km2"]
        )
        out.append({**row, "ours_ma": med, "ours_lo_ma": lo, "ours_hi_ma": hi})
    return out
