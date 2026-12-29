"""Brain coral tiles in latitude and longitude, for work on other images (CTX crater counts, other datasets).

For every image with a classifier mask, places each brain coral tile (512 x 512 full-resolution pixels, one mask
pixel) on the ground through the HiRISE RDR label and writes one row per tile: image, review status, tile row and
column, the tile centre's latitude and east longitude (planetocentric), and its size in metres. RDR positions come
from spacecraft pointing and can be off by up to a kilometre against controlled products (see the rock survey's
transfer_masks.py); register before using a tile at its own scale.

    python story/export_mask_tiles.py --out /mnt/project-files/brain-coral-masks/tiles.csv.gz [--workers 8]
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))
sys.path.insert(0, str(ROOT / "story"))

import pds_fetch
from brainterrain import pds

DATA = ROOT / "site" / "public" / "data"
TILE_PX = 512
# host landform from the HiRISE observation title (the science team's own words); empty when the title names none
LANDFORMS = (
    ("LDA", ("lobate debris apron", "debris apron", "lobate apron")),
    ("LVF", ("lineated valley", "valley fill", "lineated fill", "lineated floor")),
    ("CCF", ("concentric crater fill", "concentric fill", "crater fill")),
)


def landform(title: str) -> str:
    t = title.lower()
    return next((code for code, keys in LANDFORMS if any(k in t for k in keys)), "")


def tiles_of(obs: str) -> list[tuple[int, int, float, float, float]]:
    from PIL import Image

    with Image.open(DATA / "masks" / f"{obs}.png") as im:
        mask = np.asarray(im) > 127
    hl = pds.HiriseGeometry.from_label(pds_fetch.hirise_label(obs))
    rr, cc = np.nonzero(mask)
    lat, lon = hl.pixel_to_latlon((rr + 0.5) * TILE_PX, (cc + 0.5) * TILE_PX)
    size = TILE_PX * float(hl.label["MAP_SCALE"])
    return [
        (int(r), int(c), float(a), float(o) % 360, size)
        for r, c, a, o in zip(rr, cc, lat, lon)
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if not 1 <= a.workers <= 16:
        raise SystemExit("--workers must be 1 to 16")
    res = json.loads((DATA / "results.json").read_text())
    c, statuses = res["columns"], res["statuses"]
    todo = [(i, statuses[s]) for i, s, m in zip(c["id"], c["status"], c["mask"]) if m]
    titles = dict(zip(c["id"], c["title"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def one(item: tuple[str, str]) -> tuple[str, str, list | str]:
        try:
            return item[0], item[1], tiles_of(item[0])
        except (RuntimeError, OSError, ValueError, KeyError) as e:
            return item[0], item[1], str(e)

    n_tiles, failed = 0, []
    with gzip.open(a.out, "wt", newline="") as f, ThreadPoolExecutor(a.workers) as ex:
        w = csv.writer(f)
        w.writerow(
            [
                "image",
                "status",
                "landform",
                "title",
                "tile_row",
                "tile_col",
                "lat",
                "lon_east",
                "tile_m",
            ]
        )
        for obs, status, rows in ex.map(one, todo):
            if isinstance(rows, str):
                failed.append(f"{obs}: {rows}")
                continue
            for r in rows:
                w.writerow(
                    [
                        obs,
                        status,
                        landform(titles[obs]),
                        titles[obs],
                        r[0],
                        r[1],
                        f"{r[2]:.5f}",
                        f"{r[3]:.5f}",
                        f"{r[4]:.1f}",
                    ]
                )
            n_tiles += len(rows)
    print(f"{len(todo) - len(failed)} images, {n_tiles} brain coral tiles -> {a.out}")
    for f_ in failed:
        print("failed", f_)


if __name__ == "__main__":
    main()
