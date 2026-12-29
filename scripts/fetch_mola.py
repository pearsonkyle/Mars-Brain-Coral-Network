"""Download a coarse global elevation grid from the USGS HRSC-MOLA blended DEM.

Reads one of the DEM's published overview levels (about 0.1 degree per pixel) over HTTP and
block-averages it to a regular grid. Elevations are metres relative to the MOLA areoid.

Usage: python scripts/fetch_mola.py [--res 0.5] [--out climate/results/mola_elevation_0p5deg.npz]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

URL = ("https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/Mars/HRSC_MOLA_Blend/"
       "Mars_HRSC_MOLA_BlendDEM_Global_200mp_v2.tif.ovr")
OVERVIEW_LEVEL = 3  # 3335 x 1668 pixels
NODATA = -32768


def bin_mean(a: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Average a global equirectangular array (north-up, from 180W) onto a rows x cols grid."""
    r = (np.arange(a.shape[0]) * rows) // a.shape[0]
    c = (np.arange(a.shape[1]) * cols) // a.shape[1]
    rr, cc = np.meshgrid(r, c, indexing="ij")
    ok = np.isfinite(a)
    total = np.zeros((rows, cols))
    count = np.zeros((rows, cols))
    np.add.at(total, (rr[ok], cc[ok]), a[ok])
    np.add.at(count, (rr[ok], cc[ok]), 1)
    with np.errstate(invalid="ignore"):
        return total / count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", type=float, default=0.5, help="output grid spacing in degrees")
    ap.add_argument("--out", type=Path, default=Path("climate/results/mola_elevation_0p5deg.npz"))
    args = ap.parse_args()
    if not 0.1 <= args.res <= 5:
        raise SystemExit("--res must be between 0.1 and 5 degrees")
    os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.ovr")
    import warnings

    import rasterio  # optional dependency, only needed here

    warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

    with rasterio.open(f"/vsicurl/{URL}", overview_level=OVERVIEW_LEVEL) as src:
        dem = src.read(1).astype(float)
    dem[dem == NODATA] = np.nan
    rows, cols = round(180 / args.res), round(360 / args.res)
    grid = bin_mean(dem, rows, cols)
    lat = 90 - args.res * (np.arange(rows) + 0.5)  # north to south, like the source
    lon = -180 + args.res * (np.arange(cols) + 0.5)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, elevation=np.rint(grid).astype(np.int16), lat=lat, lon=lon,
                        source=np.array(URL), overview_level=OVERVIEW_LEVEL)
    print(args.out, grid.shape, f"{np.nanmin(grid):.0f} to {np.nanmax(grid):.0f} m")


if __name__ == "__main__":
    main()
