"""Make the map's basemap: USGS MGS MOLA colour shaded relief, 4096 x 2048 JPEG.

Source (3.2 GB GeoTIFF, simple cylindrical, -180..180 E):
https://planetarymaps.usgs.gov/mosaic/Mars_MGS_MOLA_ClrShade_merge_global_463m.tif

Run from the repo root (needs rasterio and Pillow):
    python site/scripts/make_basemap.py path/to/Mars_MGS_MOLA_ClrShade_merge_global_463m.tif
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", help="the MOLA colour shaded relief GeoTIFF (local path or /vsicurl/ URL)")
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--saturation", type=float, default=0.5)
    parser.add_argument("--brightness", type=float, default=0.78)
    parser.add_argument("--out", default=str(ROOT / "site" / "public" / "data" / "mars_basemap.jpg"))
    args = parser.parse_args()

    with rasterio.open(args.source) as src:
        height = args.width // 2
        data = src.read(out_shape=(src.count, height, args.width), resampling=Resampling.average)
    rgb = np.moveaxis(data[:3], 0, -1).astype(np.float32)
    # Mute the elevation colours so the result markers stand out.
    grey = rgb.mean(axis=-1, keepdims=True)
    rgb = ((args.saturation * rgb + (1 - args.saturation) * grey) * args.brightness).clip(0, 255).astype(np.uint8)
    Image.fromarray(rgb).save(args.out, quality=86, progressive=True)
    print(f"wrote {args.out} ({rgb.shape[1]}x{rgb.shape[0]})")


if __name__ == "__main__":
    main()
