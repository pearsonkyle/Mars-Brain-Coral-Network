"""Write ``story/data/images_env.csv.gz``: SWIM ice and MOLA terrain at every searched image centre.

Needs ``rasterio`` and ``scipy`` (not in the site's requirements) and two downloads:

* SWIM ice-consistency rasters, version 4 mid-latitude ice mapping (Morgan et al. 2021; SWIM team 2025):
  ``SWIM4MIM_Ci_0_1.tif``, ``SWIM4MIM_Ci_1_5.tif``, ``SWIM4MIM_Ci_5.tif`` from https://swim.psi.edu
* MOLA MEGDR 463 m global DEM (Smith et al. 2001):
  https://planetarymaps.usgs.gov/mosaic/Mars_MGS_MOLA_DEM_mosaic_global_463m.tif

Usage::

    python story/sample_env.py --swim DIR --mola Mars_MGS_MOLA_DEM_mosaic_global_463m.tif

Columns: ``ci_0_1``, ``ci_1_5``, ``ci_5`` (SWIM consistency, -1 to 1, for ice 0–1 m, 1–5 m and
below 5 m; empty outside the maps, which cover 60°S–60°N), ``elev_m`` (MOLA at the image centre)
and ``slope_deg_2km`` (gradient of MOLA averaged to ~1.85 km pixels).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MARS_RADIUS_M = 3396190.0
SWIM_LAYERS = ("0_1", "1_5", "5")


def image_centres() -> pd.DataFrame:
    with (ROOT / "site" / "public" / "data" / "results.json").open() as f:
        cols = json.load(f)["columns"]
    return pd.DataFrame({"id": cols["id"], "lat": cols["lat"], "lon": cols["lon"]})


def to_map_xy(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equirectangular metres on the Mars sphere, longitude wrapped to -180..180."""
    lon = ((np.asarray(lon) + 180) % 360) - 180
    return np.deg2rad(lon) * MARS_RADIUS_M, np.deg2rad(np.asarray(lat)) * MARS_RADIUS_M


def main() -> None:
    import rasterio

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--swim", type=Path, required=True, help="folder with SWIM4MIM_Ci_*.tif"
    )
    ap.add_argument("--mola", type=Path, required=True, help="MOLA 463 m DEM GeoTIFF")
    ap.add_argument(
        "--out", type=Path, default=ROOT / "story" / "data" / "images_env.csv.gz"
    )
    args = ap.parse_args()
    for layer in SWIM_LAYERS:
        if not (args.swim / f"SWIM4MIM_Ci_{layer}.tif").exists():
            raise SystemExit(f"missing {args.swim / f'SWIM4MIM_Ci_{layer}.tif'}")
    if not args.mola.exists():
        raise SystemExit(f"missing {args.mola}")

    df = image_centres()
    x, y = to_map_xy(df["lat"].to_numpy(), df["lon"].to_numpy())
    for layer in SWIM_LAYERS:
        with rasterio.open(args.swim / f"SWIM4MIM_Ci_{layer}.tif") as r:
            arr = r.read(1)
            rows, cols = (
                np.asarray(v) for v in rasterio.transform.rowcol(r.transform, x, y)
            )
            ok = (rows >= 0) & (rows < r.height) & (cols >= 0) & (cols < r.width)
            v = np.full(len(df), np.nan)
            v[ok] = arr[rows[ok], cols[ok]]
            v[v <= -30] = np.nan  # no-data
            df[f"ci_{layer}"] = v
    df = df[df["ci_1_5"].notna() | df["ci_0_1"].notna()].copy()
    x, y = to_map_xy(df["lat"].to_numpy(), df["lon"].to_numpy())

    with rasterio.open(args.mola) as r:
        z = r.read(1)
        rows, cols = (
            np.asarray(v) for v in rasterio.transform.rowcol(r.transform, x, y)
        )
    rows = np.clip(rows, 0, z.shape[0] - 1)
    cols = np.clip(cols, 0, z.shape[1] - 1)
    zs = z[: z.shape[0] // 4 * 4, : z.shape[1] // 4 * 4]
    zs = (
        zs.reshape(zs.shape[0] // 4, 4, zs.shape[1] // 4, 4)
        .mean(axis=(1, 3))
        .astype(np.float32)
    )
    gy, gx = np.gradient(zs, 1852.0)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    df["elev_m"] = z[rows, cols]
    df["slope_deg_2km"] = slope[
        np.clip(rows // 4, 0, slope.shape[0] - 1),
        np.clip(cols // 4, 0, slope.shape[1] - 1),
    ]

    out = df[["id", "ci_0_1", "ci_1_5", "ci_5", "elev_m", "slope_deg_2km"]].round(
        {"ci_0_1": 3, "ci_1_5": 3, "ci_5": 3, "slope_deg_2km": 3}
    )
    out.to_csv(args.out, index=False, compression={"method": "gzip", "mtime": 0})
    print(f"wrote {args.out}: {len(out)} images")


if __name__ == "__main__":
    main()
