"""Rock size vs local relief statistics from Mars-Rock-Detector ``rock_data.nc`` files.

``rel_elevation`` is the rock's elevation above a plane fitted to the HiRISE DTM in a
~50-75 m box around it, so positive values sit on local highs (ridges) and negative
values in local lows (troughs).  Frost sorting moves clasts by size, so it predicts a
size-dependent ridge/trough preference inside brain terrain; a passive lag predicts
rocks follow the topography regardless of size.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

ROCK_VARIABLES = ("diameter", "rel_elevation", "brain_coral", "rplane_slope_deg")


def density_per_km2(count: int, area_m2: float) -> float:
    """Number density of rocks per square kilometre."""
    if area_m2 <= 0:
        raise ValueError("area must be positive")
    return count / (area_m2 / 1e6)


def ridge_fraction_by_size(
    diameter: NDArray[np.float64], rel_elevation: NDArray[np.float64], edges: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Fraction of rocks above the local plane (rel_elevation > 0) in each diameter bin."""
    idx = np.digitize(diameter, edges) - 1
    nb = edges.size - 1
    ok = (idx >= 0) & (idx < nb)
    n = np.bincount(idx[ok], minlength=nb)
    up = np.bincount(idx[ok], weights=(rel_elevation[ok] > 0).astype(float), minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        return up / n, n


def size_relief_slope(diameter: NDArray[np.float64], rel_elevation: NDArray[np.float64]) -> tuple[float, float]:
    """Least-squares slope of relief [m] against diameter [m] and its standard error."""
    x = np.asarray(diameter, dtype=float)
    y = np.asarray(rel_elevation, dtype=float)
    xm = x - x.mean()
    sxx = np.sum(xm**2)
    slope = float(np.sum(xm * (y - y.mean())) / sxx)
    resid = y - y.mean() - slope * xm
    err = float(np.sqrt(np.sum(resid**2) / (x.size - 2) / sxx))
    return slope, err


@dataclass
class RockImage:
    """Rocks in one HiRISE image, split by the brain terrain mask."""

    name: str
    diameter: NDArray[np.float64]
    rel_elevation: NDArray[np.float64]
    in_brain: NDArray[np.bool_]
    area_total: float
    area_background: float

    @property
    def area_brain(self) -> float:
        return self.area_total - self.area_background


def load_rock_image(path: Path, min_diameter: float = 0.0) -> RockImage:
    """Read the variables needed from a ``rock_data.nc`` file."""
    import xarray as xr

    with xr.open_dataset(path) as ds:
        d = ds["diameter"].values.astype(float)
        keep = np.isfinite(d) & (d >= min_diameter) & np.isfinite(ds["rel_elevation"].values)
        return RockImage(
            name="_".join(path.parent.name.split("_")[:3]),
            diameter=d[keep],
            rel_elevation=ds["rel_elevation"].values.astype(float)[keep],
            in_brain=ds["brain_coral"].values.astype(bool)[keep],
            area_total=float(ds.attrs["total_area"]),
            area_background=float(ds.attrs["total_area_background"]),
        )
