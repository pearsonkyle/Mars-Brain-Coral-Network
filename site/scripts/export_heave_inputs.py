"""Export what the frost heave page needs from the other two repositories.

Reads the Mars-Liquid-Water-Climatology grids (ice table, depth reached by
250 K, freeze-thaw crossings per Mars year with ice at 2 cm, crossings over
the last 5 and 20 Myr) and the Mars-Rock-Detector ten-scene survey, and writes
``site/public/data/heave/mars_inputs.json``.

    python site/scripts/export_heave_inputs.py \
        --climate ../Mars-Liquid-Water-Climatology --rocks ../Mars-Rock-Detector
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import warnings
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site" / "public" / "data" / "heave" / "mars_inputs.json"
RIDGE_LIMIT_M = 0.9  # the survey's ridge and trough: beyond 0.9 m from the local 100 m plane


def check_max_lat(value: float) -> float:
    if not 0.0 < value <= 90.0:
        raise ValueError(f"--max-lat must be above 0 and at most 90, got {value}")
    return value


def rounded(values: Any, digits: int) -> Any:
    """Nested lists of floats rounded for JSON; NaN becomes None."""
    if isinstance(values, list):
        return [rounded(v, digits) for v in values]
    value = float(values)
    return None if math.isnan(value) else round(value, digits)


def ridge_trough(rows: list[dict[str, str]], region: str, limit_m: float = RIDGE_LIMIT_M) -> dict[str, float]:
    """Rock density above +limit over density below -limit, and the terrain share of each tail."""
    area = {"ridge": 0.0, "trough": 0.0, "all": 0.0}
    rocks = {"ridge": 0.0, "trough": 0.0}
    for row in rows:
        if row["region"] != region:
            continue
        km2 = float(row["terrain_km2"])
        area["all"] += km2
        if float(row["bin_lo_m"]) >= limit_m - 1e-9:
            key = "ridge"
        elif float(row["bin_hi_m"]) <= -limit_m + 1e-9:
            key = "trough"
        else:
            continue
        area[key] += km2
        rocks[key] += float(row["n_rocks"])
    if area["ridge"] <= 0.0 or area["trough"] <= 0.0 or rocks["trough"] <= 0.0:
        raise ValueError(f"no terrain or rocks beyond {limit_m} m for region {region!r}")
    ratio = (rocks["ridge"] / area["ridge"]) / (rocks["trough"] / area["trough"])
    return {"ratio": ratio, "ridge_share": area["ridge"] / area["all"], "trough_share": area["trough"] / area["all"]}


def quantile_curve(rows: list[dict[str, str]], region: str, parts: int = 10) -> list[float]:
    """Rock density in equal shares of the terrain ordered from lowest to highest, relative to the region's mean.

    The survey's bins are in metres; a bin that straddles two shares is split by area.
    """
    if parts < 2:
        raise ValueError(f"parts must be at least 2, got {parts}")
    bins = sorted((float(r["bin_lo_m"]), float(r["terrain_km2"]), float(r["n_rocks"])) for r in rows if r["region"] == region)
    area = sum(b[1] for b in bins)
    rocks = sum(b[2] for b in bins)
    if area <= 0.0 or rocks <= 0.0:
        raise ValueError(f"no terrain or rocks for region {region!r}")
    got = [0.0] * parts
    start = 0.0
    for _, km2, n in bins:
        lo, hi = start / area * parts, (start + km2) / area * parts
        start += km2
        if km2 <= 0.0:
            continue
        for k in range(int(lo), min(parts, math.ceil(hi))):
            overlap = min(hi, k + 1) - max(lo, k)
            if overlap > 0.0:
                got[k] += n * overlap / (hi - lo)
    mean = rocks / parts
    return [g / mean for g in got]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def climate_tables(climate: Path, max_lat: float) -> dict[str, Any]:
    import numpy as np

    results = climate / "data" / "results"
    with np.load(results / "freeze_thaw_grid.npz") as grid, np.load(results / "freeze_thaw_buried_0p02m.npz") as buried:
        lat = grid["lat"]
        keep = np.abs(lat) <= max_lat
        i250 = int(np.argmin(np.abs(grid["thresholds"] - 250.0)))
        # Mean of the two perihelion seasons; a latitude without ice in one of them keeps the other.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # no ice in either season: stays NaN
            z_ice = np.nanmean(grid["z_ice"][:, :, keep], axis=0)
            thaw = np.nanmean(grid["thaw_depth_250"][:, :, keep], axis=0)
            cycles = np.nanmean(buried["cycles"][:, :, i250, :][:, :, keep], axis=0)
        out: dict[str, Any] = {
            "lat": rounded(lat[keep].tolist(), 1),
            "obliquity": rounded(grid["obliquity"].tolist(), 2),
            "ice_table_m": rounded(z_ice.tolist(), 3),
            "thaw_depth_250_m": rounded(thaw.tolist(), 3),
            "cycles_per_year_250": rounded(cycles.tolist(), 1),
        }
    history = [r for r in read_csv(results / "freeze_thaw_history.csv") if abs(float(r["lat"])) <= max_lat]
    out["history"] = {
        "lat": [float(r["lat"]) for r in history],
        "cycles_5myr": [round(float(r["cycles_5myr"])) for r in history],
        "cycles_20myr": [round(float(r["cycles_20myr"])) for r in history],
    }
    out["bands"] = json.loads((results / "freeze_thaw_bands.json").read_text())["bands"]
    return out


def survey_table(rocks: Path) -> list[dict[str, Any]]:
    output = rocks / "output"
    by_scene: dict[str, dict[str, Any]] = {}
    for row in read_csv(output / "rockdetector_v1_region_summary_all_scenes.csv"):
        scene = by_scene.setdefault(row["scene"], {"scene": row["scene"]})
        key = "brain_coral" if row["region"] == "brain_coral" else "outside"
        scene[f"{key}_per_km2"] = round(float(row["density_per_km2"]))
    for name, scene in by_scene.items():
        rows = read_csv(output / f"{name}_RED_A_01_ORTHO" / "rockdetector_v1" / "analysis_100m" / "elevation_enrichment.csv")
        for key in ("brain_coral", "outside"):
            got = ridge_trough(rows, key)
            scene[f"{key}_ridge_trough"] = round(got["ratio"], 3)
            scene[f"{key}_tail_share"] = round(0.5 * (got["ridge_share"] + got["trough_share"]), 4)
            scene[f"{key}_by_elevation"] = [round(v, 3) for v in quantile_curve(rows, key)]
        scene["density_ratio"] = round(scene["brain_coral_per_km2"] / scene["outside_per_km2"], 3)
    return sorted(by_scene.values(), key=lambda s: s["scene"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--climate", type=Path, required=True, help="checkout of Mars-Liquid-Water-Climatology")
    parser.add_argument("--rocks", type=Path, required=True, help="checkout of Mars-Rock-Detector with the ten-scene survey")
    parser.add_argument("--max-lat", type=float, default=75.0, help="keep latitudes up to this (degrees)")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    max_lat = check_max_lat(args.max_lat)
    for path in (args.climate / "data" / "results", args.rocks / "output"):
        if not path.is_dir():
            parser.error(f"{path} does not exist")
    data = {
        "source": {
            "climate": "pearsonkyle/Mars-Liquid-Water-Climatology data/results (nominal surface, threshold 250 K)",
            "rocks": "pearsonkyle/Mars-Rock-Detector output/rockdetector_v1 (ten brain coral scenes, 100 m plane)",
            "ridge_limit_m": RIDGE_LIMIT_M,
        },
        "climate": climate_tables(args.climate, max_lat),
        "survey": survey_table(args.rocks),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        json.dump(data, handle, separators=(",", ":"))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
