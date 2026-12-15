"""Elevation-aware freeze-thaw and ground-ice water maps over the last 20 Myr.

Inputs: climate/results/ice_table_elevation.npz (scripts/run_ice_elevation.py), the 2 cm
buried-ice grid (*_polar.npz), the MOLA grid (scripts/fetch_mola.py) and the Laskar solution.
Writes:
  climate/results/spots_1deg.npz      maps on a 1 degree grid (both thresholds)
  climate/results/spots_detection.csv detection rate against each map, mid-latitudes only
  web/public/data/maps.json           the maps as bytes for the explorer

Usage: python scripts/export_spots.py
"""
from __future__ import annotations

import base64
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from climate.detections import STRONG_SEGMENTATION_PERCENT, load_catalog  # noqa: E402
from climate.elevation import TRIPLE_POINT_PA, ElevationGrid, load_elevation, surface_pressure  # noqa: E402
from climate.history import load_laskar, mars_years_per_step  # noqa: E402
from climate.spots import elevation_totals, to_map  # noqa: E402

RES = Path("climate/results")
THRESHOLDS = (250.0, 273.0)
MID_LATITUDES = (25.0, 60.0)


def regrid(grid: ElevationGrid, factor: int) -> ElevationGrid:
    """Average an elevation grid by an integer factor (0.5 deg -> 1 deg with factor 2)."""
    r, c = grid.elevation.shape
    e = grid.elevation.reshape(r // factor, factor, c // factor, factor).mean(axis=(1, 3))
    return ElevationGrid(elevation=e, lat=grid.lat.reshape(-1, factor).mean(axis=1),
                         lon=grid.lon.reshape(-1, factor).mean(axis=1))


def to_bytes(values: np.ndarray, vmax: float, log: bool = False) -> str:
    """Scale a map to 0-255 (0 reserved for zero) and base64 it, rows north to south."""
    v = np.nan_to_num(values, nan=0.0)
    if log:
        scaled = np.where(v > 0, 1 + 254 * np.log1p(v) / np.log1p(vmax), 0)
    else:
        scaled = np.where(v > 0, 1 + 254 * v / vmax, 0)
    return base64.b64encode(np.clip(np.rint(scaled), 0, 255).astype(np.uint8).tobytes()).decode("ascii")


def rate_by_quantile(values: np.ndarray, detected: np.ndarray, n_bins: int = 5) -> list[dict]:
    """Detection rate of images in equal-count bins of a map value."""
    edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        inside = (values >= lo) & ((values < hi) | (hi == edges[-1]))
        if inside.sum():
            rows.append({"lo": float(lo), "hi": float(hi), "images": int(inside.sum()),
                         "rate": float(detected[inside].mean())})
    return rows


def main() -> None:
    elev_run = np.load(RES / "ice_table_elevation.npz")
    with np.load(RES / "freeze_thaw_buried_0p02m_polar.npz") as b:
        cycles = {t: b["cycles"][:, :, list(b["thresholds"]).index(t)] for t in THRESHOLDS}
        if not np.allclose(b["lat"], elev_run["lat"]) or not np.allclose(b["obliquity"], elev_run["obliquity"]):
            raise ValueError("elevation and buried-ice runs must share latitudes and obliquities")
    history = load_laskar(Path("climate/data/INSOLN.LA2004.MARS.ASC")).since(20)
    per_step = mars_years_per_step(float(np.median(np.diff(history.time_kyr))))
    lat_axis, elev_axis, obl = elev_run["lat"], elev_run["elevation"], elev_run["obliquity"]

    dem = regrid(load_elevation(RES / "mola_elevation_0p5deg.npz"), 2)
    maps: dict[str, np.ndarray] = {"elevation": dem.elevation, "pressure": surface_pressure(dem.elevation)}
    tables = {}
    for t in THRESHOLDS:
        tot = elevation_totals(history, obl, elev_run["z_ice"], cycles[t], per_step)
        tables[t] = tot
        maps[f"cycles_{t:.0f}"] = to_map(tot["cycles"], elev_axis, lat_axis, dem.elevation, dem.lat) / 1e6
        maps[f"active_{t:.0f}"] = to_map(tot["active"], elev_axis, lat_axis, dem.elevation, dem.lat)
    maps["water_cm"] = to_map(tables[250.0]["water_cm"], elev_axis, lat_axis, dem.elevation, dem.lat)
    np.savez_compressed(RES / "spots_1deg.npz", lat=dem.lat, lon=dem.lon, **maps)

    # Do detections follow the maps beyond latitude? Compare images within the mid-latitudes.
    cat = load_catalog(Path("output/statevector.json"), Path("Brain Coral Assessment - Revised_Table.csv"))
    real = cat.select({"unvetted", "confirmed", "maybe"}, STRONG_SEGMENTATION_PERCENT)
    s_lat, s_lon = cat.searched_lat, cat.searched_lon
    # load_catalog lists the flagged images first among the searched ones.
    detected = np.zeros(s_lat.size, dtype=bool)
    detected[: real.size] = real
    mid = (np.abs(s_lat) >= MID_LATITUDES[0]) & (np.abs(s_lat) <= MID_LATITUDES[1])
    i = np.abs(dem.lat[None, :] - s_lat[mid][:, None]).argmin(axis=1)
    lon180 = (s_lon[mid] + 180.0) % 360.0 - 180.0
    j = np.abs((dem.lon[None, :] - lon180[:, None] + 180.0) % 360.0 - 180.0).argmin(axis=1)
    with open(RES / "spots_detection.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["map", "bin_lo", "bin_hi", "images", "detection_rate"])
        summary = {}
        for name in ("elevation", "pressure", "water_cm", "cycles_250", "cycles_273"):
            rows = rate_by_quantile(maps[name][i, j], detected[mid])
            summary[name] = rows
            for r in rows:
                wr.writerow([name, f"{r['lo']:.4g}", f"{r['hi']:.4g}", r["images"], f"{r['rate']:.4f}"])
    print(json.dumps({k: [(round(r["lo"], 2), round(r["rate"], 3)) for r in v] for k, v in summary.items()}))
    print("images with any detection, mid-latitudes:", int(detected[mid].sum()), "of", int(mid.sum()))

    web = {
        "lat": [float(x) for x in dem.lat], "lon": [float(x) for x in dem.lon],
        "triple_point_pa": TRIPLE_POINT_PA,
        "layers": {
            "cycles_250": {"max": float(np.nanmax(maps["cycles_250"])), "log": True, "unit": "million cycles",
                           "data": to_bytes(maps["cycles_250"], float(np.nanmax(maps["cycles_250"])), log=True)},
            "cycles_273": {"max": float(max(np.nanmax(maps["cycles_273"]), 1e-6)), "log": True,
                           "unit": "million cycles",
                           "data": to_bytes(maps["cycles_273"], float(max(np.nanmax(maps["cycles_273"]), 1e-6)),
                                            log=True)},
            "water_cm": {"max": float(np.nanmax(maps["water_cm"])), "log": False, "unit": "cm of water",
                         "data": to_bytes(maps["water_cm"], float(np.nanmax(maps["water_cm"])))},
            "pressure": {"max": float(np.nanmax(maps["pressure"])), "log": False, "unit": "Pa",
                         "data": to_bytes(np.where(maps["pressure"] > TRIPLE_POINT_PA, maps["pressure"], 0),
                                          float(np.nanmax(maps["pressure"])))},
        },
    }
    out = Path("web/public/data/maps.json")
    out.write_text(json.dumps(web, separators=(",", ":")))
    print(out, out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
