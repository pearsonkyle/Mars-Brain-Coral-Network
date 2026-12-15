"""Export detections and model grids to small JSON files for the web viewer (web/public/data).

Usage: python scripts/export_web_data.py --rocks ../Mars-Rock-Detector/output
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from climate.detections import (  # noqa: E402
    STRONG_SEGMENTATION_PERCENT,
    latitude_band,
    latitude_rate,
    load_catalog,
)
from climate.history import encode_state  # noqa: E402


def clean(values) -> list:
    """Round floats for compact JSON and turn NaN into null."""
    out = []
    for v in np.asarray(values, dtype=float).ravel():
        out.append(None if math.isnan(v) else round(float(v), 4))
    return out


def segments(lat: np.ndarray, mask: np.ndarray) -> list[list[float]]:
    """Contiguous latitude runs where ``mask`` is true, as [start, end] pairs."""
    runs: list[list[float]] = []
    start = None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if start is not None and (not m or i == mask.size - 1):
            end = i if m else i - 1
            runs.append([float(lat[start]), float(lat[end])])
            start = None
    return runs


def export_detections(cat, out: Path) -> None:
    conf = cat.vetted_label == "confirmed"
    strong = cat.select({"unvetted"}, STRONG_SEGMENTATION_PERCENT)
    points = [{"lat": round(float(a), 3), "lon": round(float(b), 3), "kind": "confirmed"}
              for a, b in zip(cat.vetted_lat[conf], cat.vetted_lon[conf], strict=True)]
    points += [{"lat": round(float(a), 3), "lon": round(float(b), 3), "kind": "candidate"}
               for a, b in zip(cat.flagged_lat[strong], cat.flagged_lon[strong], strict=True)]
    real = cat.select({"unvetted", "confirmed", "maybe"}, STRONG_SEGMENTATION_PERCENT)
    rate = latitude_rate(cat.searched_lat, cat.flagged_lat[real], np.arange(-70.0, 71.0, 1.0))
    out.write_text(json.dumps({
        "points": points,
        "rate": {"lat": clean(rate["lat"]), "rate": clean(rate["rate"]), "n": rate["n_searched"].tolist()},
        "bands": [
            {"name": name, "range": [round(v, 1) for v in latitude_band(cat.vetted_lat[conf], name)],
             "confirmed": int(((cat.vetted_lat[conf] > 0) == (name == "north")).sum())}
            for name in ("north", "south")
        ],
        "n_searched": int(cat.searched_lat.size),
    }, separators=(",", ":")))


def export_ice(grid: Path, buried: Path, surfaces: Path | None, out: Path) -> None:
    with np.load(grid) as g, np.load(buried) as b:
        lat, obl, lp = g["lat"], g["obliquity"], g["ls_perihelion"]
        cases = []
        for p in range(lp.size):
            for i in range(obl.size):
                z = g["z_ice"][p, i]
                ice = ~np.isnan(z) & (z <= 1.0)
                warm = b["cycles"][p, i, 1] > 0
                cases.append({
                    "perihelion": float(lp[p]), "obliquity": float(obl[i]),
                    "ice": segments(lat, ice), "brine": segments(lat, warm),
                    "z_ice": clean(z), "cycles250": clean(b["cycles"][p, i, 1]), "tmax2cm": clean(b["tmax_ice"][p, i]),
                    "s": base64.b64encode(encode_state(z, b["cycles"][p, i, 1]).tobytes()).decode("ascii"),
                    "s273": base64.b64encode(encode_state(z, b["cycles"][p, i, 0]).tobytes()).decode("ascii"),
                })
        data = {"lat": clean(lat), "obliquities": clean(obl), "perihelia": clean(lp), "cases": cases}
    if surfaces is not None and surfaces.exists():
        with np.load(surfaces) as s, warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # latitudes with no ice in any perihelion case
            data["surfaces"] = {
                "lat": clean(s["lat"]), "names": [str(n) for n in s["surfaces"]],
                "obliquities": clean(s["obliquity"]),
                "z_ice": [[clean(np.nanmin(s["z_ice"][:, i, k], axis=0)) for i in range(s["obliquity"].size)]
                          for k in range(s["surfaces"].size)],
            }
    out.write_text(json.dumps(data, separators=(",", ":")))


def _maybe_float(value: str) -> float | None:
    return None if value in ("", "nan") else float(value)


def export_rocks(csv_path: Path, out: Path) -> None:
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    prefix = "ridge_frac_brain_"
    sizes = [k.removeprefix(prefix).removesuffix("m") for k in rows[0] if k.startswith(prefix)]
    images = [
        {
            "image": r["image"],
            "brain": [_maybe_float(r[f"ridge_frac_brain_{s}m"]) for s in sizes],
            "background": [_maybe_float(r[f"ridge_frac_bg_{s}m"]) for s in sizes],
        }
        for r in rows
    ]
    out.write_text(json.dumps({"diameters": [float(s) for s in sizes], "images": images}, separators=(",", ":")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("web/public/data"))
    args = ap.parse_args()
    res = Path("climate/results")
    args.out.mkdir(parents=True, exist_ok=True)
    cat = load_catalog(Path("output/statevector.json"), Path("Brain Coral Assessment - Revised_Table.csv"))
    export_detections(cat, args.out / "detections.json")
    polar = (res / "freeze_thaw_grid_polar.npz").exists()
    sfx = "_polar" if polar else ""
    export_ice(res / f"freeze_thaw_grid{sfx}.npz", res / f"freeze_thaw_buried_0p02m{sfx}.npz",
               res / "step2_surfaces_eq.npz", args.out / "ice.json")
    if (res / "rock_sorting.csv").exists():
        export_rocks(res / "rock_sorting.csv", args.out / "rocks.json")
    tex = args.out.parent / "textures"
    tex.mkdir(exist_ok=True)
    shutil.copy("figures/Mars_HRSC_MOLA_BlendDEM_Global_200mp_1024.jpeg", tex / "mola.jpg")
    for f in sorted(args.out.glob("*.json")):
        print(f, f.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
