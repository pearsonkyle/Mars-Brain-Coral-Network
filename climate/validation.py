"""Compare model ice-table results with published values.

Each benchmark names the paper, the published number and how we read the same
quantity from our grids, so the comparison can be re-run whenever the model changes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def ice_edge(z_ice: NDArray[np.float64], lat: NDArray[np.float64], north: bool = True,
             max_depth: float = 1.0) -> float:
    """Most equatorward latitude with stable ice within ``max_depth`` metres (NaN if none)."""
    ok = ~np.isnan(z_ice) & (z_ice <= max_depth)
    sel = ok & ((lat > 0) if north else (lat < 0))
    if not sel.any():
        return float("nan")
    return float(lat[sel].min() if north else lat[sel].max())


@dataclass(frozen=True)
class Benchmark:
    source: str
    quantity: str
    published: str
    low: float
    high: float
    model: float = float("nan")

    @property
    def passes(self) -> bool:
        return bool(self.low <= self.model <= self.high)


def run_benchmarks(grid: dict[str, NDArray]) -> list[Benchmark]:
    """Benchmarks against the nominal grid (``freeze_thaw_grid.npz``, present perihelion)."""
    lat, obl, z = grid["lat"], grid["obliquity"], grid["z_ice"][0]

    def edge_at(o: float, north: bool = True) -> float:
        return ice_edge(z[int(np.argmin(np.abs(obl - o)))], lat, north)

    low_obl = 0.5 * (edge_at(15) + abs(edge_at(15, north=False)))
    high_obl = 0.5 * (edge_at(35) + abs(edge_at(35, north=False)))
    shift = edge_at(25.19) - edge_at(30)
    j68 = int(np.argmin(np.abs(lat - 68)))
    i_now = int(np.argmin(np.abs(obl - 25.19)))
    return [
        Benchmark("Vos et al. 2023, JGR Planets", "ice margin at 35 deg obliquity, abs. latitude",
                  "equatorward of ~35 deg", 30.0, 40.0, high_obl),
        Benchmark("Vos et al. 2023, JGR Planets", "ice margin at 15 deg obliquity, abs. latitude",
                  "about 60 deg", 55.0, 66.0, low_obl),
        Benchmark("Schorghofer 2007; Schorghofer & Forget 2012", "swing of the margin, 15 vs 35 deg obliquity (deg)",
                  "~35 deg (between ~30 and ~65)", 25.0, 45.0, edge_at(15) - edge_at(35)),
        Benchmark("Chamberlain & Boynton 2007, JGR", "northern limit shift for 25 -> 30 deg obliquity",
                  "~15 deg per 5 deg of obliquity", 10.0, 20.0, shift),
        Benchmark("Head et al. 2003, Nature", "ice-rich mantle reach at 30-35 deg obliquity",
                  "down to ~30 deg latitude", 28.0, 40.0, edge_at(35)),
        Benchmark("Phoenix lander (Smith et al. 2009)", "ice-table depth at 68 N today (cm)",
                  "~5 cm", 2.0, 20.0, 100 * float(z[i_now, j68])),
    ]


def to_markdown(rows: list[Benchmark]) -> str:
    head = "| Source | Quantity | Published | Model | Within range |\n| --- | --- | --- | --- | --- |\n"
    body = "".join(
        f"| {b.source} | {b.quantity} | {b.published} | {b.model:.1f} | {'yes' if b.passes else 'no'} |\n"
        for b in rows
    )
    return head + body
