"""Rock density, size and position on the relief against distance from the brain coral edge.

Reads the per-rock tables of the rock survey (Mars-Rock-Detector, `python -m rockdetector analyze`:
one Parquet file per HiRISE scene, with scenes.json and the brain coral masks) and writes
site/public/data/heave/rock_edges.json for the Frost heave page.

    python site/scripts/rock_edges.py --survey /path/to/rock-survey

The masks are coarse grids (about 129 m a cell) stretched over each image, so distance from the
edge is measured on that grid and nothing finer than a cell is resolved. Distance is positive
inside brain coral. A row of the grid counts from the first to the last cell that holds rocks,
without those two cells: the image does not fill the grid's corners, and no image file is read here.

Needs numpy, scipy, pyarrow and Pillow.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "public" / "data" / "heave" / "rock_edges.json"
MIN_DIAMETER_M = 0.75  # the survey's completeness limit, 3 px
FAR_OUTSIDE_M = -500.0  # the reference density is taken further outside than this
COLUMNS = ["row", "col", "diameter_m", "rel_elev_m"]


def signed_distance(mask: np.ndarray, cell_m: float) -> np.ndarray:
    """Distance of each cell centre from the mask's edge in metres, positive inside the mask."""
    from scipy.ndimage import distance_transform_edt

    mask = np.asarray(mask, dtype=bool)
    if mask.all() or not mask.any():
        raise ValueError("the mask has no edge: it is all inside or all outside")
    if not cell_m > 0:
        raise ValueError(f"cell size must be positive, got {cell_m}")
    inside = distance_transform_edt(mask) - 0.5
    outside = distance_transform_edt(~mask) - 0.5
    return np.where(mask, inside, -outside) * cell_m


def cell_index(
    rows: np.ndarray, cols: np.ndarray, image_shape: tuple[int, int], mask_shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """The mask cell of each image position, the mask stretched over the whole image."""
    rows, cols = np.asarray(rows, dtype=float), np.asarray(cols, dtype=float)
    if rows.size and (rows.min() < 0 or rows.max() >= image_shape[0] or cols.min() < 0 or cols.max() >= image_shape[1]):
        raise ValueError(f"rock positions outside the image of shape {image_shape}")
    i = np.minimum((rows * mask_shape[0] / image_shape[0]).astype(int), mask_shape[0] - 1)
    j = np.minimum((cols * mask_shape[1] / image_shape[1]).astype(int), mask_shape[1] - 1)
    return i, j


def valid_cells(counts: np.ndarray) -> np.ndarray:
    """Cells wholly inside the imaged strip: between each row's first and last cell with rocks."""
    valid = np.zeros(counts.shape, dtype=bool)
    for i, row in enumerate(counts):
        filled = np.flatnonzero(row)
        if filled.size >= 3:
            valid[i, filled[0] + 1 : filled[-1]] = True
    return valid


@dataclass(frozen=True)
class Geometry:
    """A scene's mask grid: distance from the edge, the imaged cells, and each rock's cell."""

    distance: np.ndarray
    valid: np.ndarray
    i: np.ndarray
    j: np.ndarray
    cell_m: float
    cell_km2: float

    @property
    def rock_distance(self) -> np.ndarray:
        """Distance from the edge at each rock, metres, positive inside."""
        return self.distance[self.i, self.j]

    @property
    def rock_valid(self) -> np.ndarray:
        """Whether each rock lies in a wholly imaged cell."""
        return self.valid[self.i, self.j]

    def area_km2(self, cells: np.ndarray) -> float:
        """Imaged area of the cells chosen by a boolean grid."""
        return float((cells & self.valid).sum() * self.cell_km2)


def scene_geometry(mask: np.ndarray, image_shape: tuple[int, int], scale_m: float, rows: np.ndarray, cols: np.ndarray) -> Geometry:
    """Place a scene's rocks on its mask grid."""
    mask = np.asarray(mask, dtype=bool)
    cell_rows = image_shape[0] / mask.shape[0] * scale_m
    cell_cols = image_shape[1] / mask.shape[1] * scale_m
    cell_m = float(np.sqrt(cell_rows * cell_cols))
    i, j = cell_index(rows, cols, image_shape, mask.shape)
    counts = np.zeros(mask.shape, dtype=int)
    np.add.at(counts, (i, j), 1)
    return Geometry(signed_distance(mask, cell_m), valid_cells(counts), i, j, cell_m, cell_rows * cell_cols / 1e6)


def _or_none(value: float, digits: int) -> float | None:
    return round(float(value), digits) if np.isfinite(value) else None


def scene_profile(
    mask: np.ndarray,
    image_shape: tuple[int, int],
    scale_m: float,
    rows: np.ndarray,
    cols: np.ndarray,
    diameter: np.ndarray,
    rel_elev: np.ndarray,
    edges_m: np.ndarray,
    min_diameter_m: float = MIN_DIAMETER_M,
) -> dict[str, Any]:
    """One scene's rocks binned by distance from the brain coral edge (`edges_m`, metres, rising)."""
    g = scene_geometry(mask, image_shape, scale_m, rows, cols)
    distance, valid, i, j, cell_m = g.distance, g.valid, g.i, g.j, g.cell_m
    cell_rows = cell_cols = float(np.sqrt(g.cell_km2 * 1e6))

    keep = (np.asarray(diameter) >= min_diameter_m) & valid[i, j]
    rock_distance = distance[i[keep], j[keep]]
    rock_bin = np.digitize(rock_distance, edges_m) - 1
    cell_bin = np.digitize(distance[valid], edges_m) - 1
    diameter, rel_elev = np.asarray(diameter)[keep], np.asarray(rel_elev)[keep]

    n_bins = len(edges_m) - 1
    rocks, area, size, highs = [], [], [], []
    for b in range(n_bins):
        here = rock_bin == b
        on_dtm = here & np.isfinite(rel_elev)
        rocks.append(int(here.sum()))
        area.append(float((cell_bin == b).sum() * cell_rows * cell_cols / 1e6))
        size.append(_or_none(np.median(diameter[here]) if here.any() else np.nan, 3))
        highs.append(_or_none((rel_elev[on_dtm] > 0).mean() if on_dtm.sum() >= 100 else np.nan, 4))
    density = [r / a if a > 0 else np.nan for r, a in zip(rocks, area, strict=True)]

    centres = 0.5 * (edges_m[:-1] + edges_m[1:])
    far = [k for k in range(n_bins) if centres[k] < FAR_OUTSIDE_M and area[k] > 0]
    if not far:
        far = [k for k in range(n_bins) if centres[k] < 0 and area[k] > 0]
    reference = sum(rocks[k] for k in far) / sum(area[k] for k in far) if far else np.nan
    return {
        "cell_m": round(cell_m, 1),
        "rocks": rocks,
        "area_km2": [round(a, 3) for a in area],
        "density_per_km2": [_or_none(d, 1) for d in density],
        "relative_density": [_or_none(d / reference, 4) for d in density],
        "median_diameter_m": size,
        "share_on_highs": highs,
    }


def summarise(scenes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The median scene, the quartiles and the number of scenes per distance bin."""
    out: dict[str, Any] = {}
    for key in ("relative_density", "share_on_highs", "median_diameter_m"):
        table = np.array([[np.nan if v is None else v for v in s[key]] for s in scenes.values()], dtype=float)
        n = np.isfinite(table).sum(axis=0)
        cols = [table[np.isfinite(table[:, k]), k] for k in range(table.shape[1])]
        out[key] = {
            "median": [_or_none(np.median(c) if c.size else np.nan, 4) for c in cols],
            "low": [_or_none(np.percentile(c, 25) if c.size else np.nan, 4) for c in cols],
            "high": [_or_none(np.percentile(c, 75) if c.size else np.nan, 4) for c in cols],
            "scenes": [int(v) for v in n],
        }
    return out


def read_scene(survey: Path, scene: str, info: dict[str, Any], edges_m: np.ndarray, min_diameter_m: float) -> dict[str, Any]:
    """Read one scene's table and mask and bin its rocks."""
    import pyarrow.parquet as pq
    from PIL import Image

    with Image.open(survey / "masks" / info["mask_file"]) as image:
        mask = np.array(image) > 0
    table = pq.read_table(survey / f"{scene}_rocks.parquet", columns=COLUMNS)
    return scene_profile(
        mask,
        tuple(info["image_shape"]),
        float(info["scale_m"]),
        rows=table["row"].to_numpy(),
        cols=table["col"].to_numpy(),
        diameter=table["diameter_m"].to_numpy(),
        rel_elev=table["rel_elev_m"].to_numpy(),
        edges_m=edges_m,
        min_diameter_m=min_diameter_m,
    )


def main() -> None:
    """Bin every scene of a survey folder and write the JSON."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--survey", type=Path, required=True, help="folder with <scene>_rocks.parquet, scenes.json, masks/")
    parser.add_argument("--bin-m", type=float, default=130.0, help="width of a distance bin; not below the mask's cell")
    parser.add_argument("--reach-m", type=float, default=1040.0, help="distance from the edge covered on each side")
    parser.add_argument("--min-diameter-m", type=float, default=MIN_DIAMETER_M)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if not args.survey.is_dir():
        parser.error(f"--survey {args.survey} is not a folder")
    if not 100.0 <= args.bin_m <= 2000.0:
        parser.error("--bin-m must be between 100 and 2000 m (the masks' cells are about 129 m)")
    if not args.bin_m <= args.reach_m <= 20000.0:
        parser.error("--reach-m must be between --bin-m and 20000 m")
    if not 0.0 <= args.min_diameter_m <= 10.0:
        parser.error("--min-diameter-m must be between 0 and 10 m")

    steps = round(args.reach_m / args.bin_m)
    edges_m = np.arange(-steps, steps + 1) * args.bin_m
    with (args.survey / "scenes.json").open() as handle:
        catalog = json.load(handle)
    # Control scenes hold no brain coral and have no mask: there is no edge to measure from.
    catalog = {name: info for name, info in catalog.items() if info.get("mask_file") and info.get("kind") != "control"}
    scenes = {name: read_scene(args.survey, name, info, edges_m, args.min_diameter_m) for name, info in sorted(catalog.items())}
    result = {
        "note": "Distance from the brain coral edge on the mask's grid, positive inside. Density relative to ground "
        f"more than {-FAR_OUTSIDE_M:.0f} m outside. Rocks of {args.min_diameter_m} m and larger.",
        "edges_m": [float(e) for e in edges_m],
        "min_diameter_m": args.min_diameter_m,
        "summary": summarise(scenes),
        "scenes": scenes,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        json.dump(result, handle, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
