"""How wide must a polygon be before its centre cracks again? The spacing of thermal contraction cracks.

crack_depth.py gives the tension that a winter builds in unbroken ice-cemented ground, by depth. A crack frees the
ground beside it; the stress comes back with distance. A polygon whose centre still reaches the strength of frozen
soil splits; one whose centre stays below it lasts. So the polygon size is the width at which the centre's stress
just equals the strength, and ground stressed only a little above its strength makes large polygons (Mellon et al.
2008, section 5 and Figure 13, who solve this with a viscoelastic finite-element model).

Here the same question is solved elastically, at the moment of peak stress: a block from a crack (x = 0) to the
polygon's centre (x = half the width), in plane strain, carries the unbroken stress sigma0(z); the crack face is
freed down to the crack's depth by adding the opposite traction, and the response is found with bilinear finite
elements. Below the crack and at the centre the block cannot move sideways; the base slides.

    python site/scripts/polygon_stress.py

reads site/public/data/heave/crack_depth_phoenix.json and crack_depth_40n.json (written by crack_depth.py, see the
README) and writes site/public/data/heave/polygon_stress.json. Needs numpy and scipy. About 2 minutes.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

DATA = Path(__file__).resolve().parents[1] / "public" / "data" / "heave"
STRENGTH_PA = (2.0e6, 3.0e6)
POISSON = 0.4
WIDTHS_M = (1.0, 300.0)
# Published for the Phoenix latitude (Mellon et al. 2008): polygon size by ice table depth, m.
PUBLISHED = {"ice 0.02 to 0.06 m": "about 5 m", "ice a little over 0.10 m": "about 20 m", "ice 0.20 m or more": "no cracking"}

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Relieved:
    """Stress left at the polygon's centre by depth (Pa), and how far the crack's face moved at the surface (m)."""

    centre: Array
    mouth_opening: float


def graded(start: float, stop: float, cells: int, first: float) -> Array:
    """Node positions from start to stop whose spacing grows geometrically from `first`."""
    if not (stop > start and cells >= 2 and 0 < first < (stop - start)):
        raise ValueError("need stop above start, two cells or more and a first cell smaller than the span")
    span = stop - start
    if first * cells >= span:
        return np.linspace(start, stop, cells + 1)
    ratio = brentq(lambda r: first * (r**cells - 1) / (r - 1) - span, 1.0 + 1e-9, 10.0)
    steps = first * ratio ** np.arange(cells)
    nodes = start + np.concatenate([[0.0], np.cumsum(steps)])
    nodes[-1] = stop
    return nodes


def _element_stiffness(dx: float, dz: float, d: Array) -> Array:
    """8 x 8 stiffness of a bilinear rectangle (2 x 2 Gauss points); nodes anticlockwise from the low corner."""
    g = 1 / np.sqrt(3)
    k = np.zeros((8, 8))
    for xi in (-g, g):
        for eta in (-g, g):
            dn_dxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
            dn_deta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
            dn_dx, dn_dz = dn_dxi * 2 / dx, dn_deta * 2 / dz
            b = np.zeros((3, 8))
            b[0, 0::2], b[1, 1::2], b[2, 0::2], b[2, 1::2] = dn_dx, dn_dz, dn_dz, dn_dx
            k += b.T @ d @ b * (dx * dz / 4)
    return k


def relieve(x: Array, z: Array, before: Array, crack_depth: float, poisson: float, youngs: float) -> Relieved:
    """Free the face x = x[0] down to `crack_depth` in ground carrying the horizontal stress `before`(z)."""
    x, z, before = (np.asarray(v, dtype=float) for v in (x, z, before))
    if z.shape != before.shape:
        raise ValueError("the stress profile must match the depth nodes")
    if crack_depth < 0:
        raise ValueError("crack depth must not be negative")
    if not 0 <= poisson < 0.5 or youngs <= 0:
        raise ValueError("Poisson's ratio must be in [0, 0.5) and Young's modulus positive")
    nx, nz = x.size, z.size
    lam = youngs * poisson / ((1 + poisson) * (1 - 2 * poisson))
    mu = youngs / (2 * (1 + poisson))
    d = np.array([[lam + 2 * mu, lam, 0], [lam, lam + 2 * mu, 0], [0, 0, mu]])
    node = np.arange(nx * nz).reshape(nz, nx)
    rows, cols, vals = [], [], []
    for j in range(nz - 1):
        dz = z[j + 1] - z[j]
        for i in range(nx - 1):
            ke = _element_stiffness(x[i + 1] - x[i], dz, d)
            n = np.array([node[j, i], node[j, i + 1], node[j + 1, i + 1], node[j + 1, i]])
            dof = np.column_stack([2 * n, 2 * n + 1]).ravel()
            rows.append(np.repeat(dof, 8))
            cols.append(np.tile(dof, 8))
            vals.append(ke.ravel())
    stiffness = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * nx * nz, 2 * nx * nz)).tocsr()
    # The traction that frees the face, as forces on its nodes (linear in each segment).
    force = np.zeros(2 * nx * nz)
    open_face = z <= crack_depth + 1e-9
    for j in range(nz - 1):
        if open_face[j] and open_face[j + 1]:
            dz = z[j + 1] - z[j]
            force[2 * node[j, 0]] += dz * (2 * before[j] + before[j + 1]) / 6
            force[2 * node[j + 1, 0]] += dz * (before[j] + 2 * before[j + 1]) / 6
    fixed = np.zeros(2 * nx * nz, dtype=bool)
    fixed[2 * node[:, -1]] = True  # the centre is a mirror
    fixed[2 * node[~open_face, 0]] = True  # so is the ground below the crack
    fixed[2 * node[-1, :] + 1] = True  # the base slides
    free = ~fixed
    u = np.zeros(2 * nx * nz)
    if force.any():
        u[free] = spsolve(csr_matrix(stiffness[free][:, free]), force[free])
    # Horizontal stress change in the last column of elements, averaged to the centre's nodes.
    dx = x[-1] - x[-2]
    ux, uz = u[0::2].reshape(nz, nx), u[1::2].reshape(nz, nx)
    exx = (ux[:, -1] - ux[:, -2]) / dx
    ezz_cells = (uz[1:, -1] - uz[:-1, -1]) / np.diff(z)
    ezz = np.concatenate([[ezz_cells[0]], 0.5 * (ezz_cells[1:] + ezz_cells[:-1]), [ezz_cells[-1]]])
    change = (lam + 2 * mu) * exx + lam * ezz
    return Relieved(centre=before + change, mouth_opening=float(ux[0, 0]))


def centre_share(width: float, z: Array, before: Array, crack_depth: float, poisson: float) -> float:
    """Peak stress at the centre of a polygon of a given width, as a share of the unbroken peak."""
    if width <= 0:
        raise ValueError("width must be positive")
    half = width / 2
    x = graded(0.0, half, 40, min(0.05, half / 80))
    out = relieve(x, z, before, crack_depth, poisson, youngs=1.0e10)
    k = int(np.argmax(before))
    return float(out.centre[k] / before[k])


def polygon_size(z: Array, before: Array, crack_depth: float, strength: float, poisson: float) -> float | None:
    """Width at which the centre's peak stress equals the strength; None when the ground never reaches it.

    A width at the end of the searched range means polygons of that size or larger.
    """
    peak = float(np.max(before))
    if peak < strength:
        return None
    gap = lambda w: centre_share(w, z, before, crack_depth, poisson) * peak - strength
    low, high = WIDTHS_M
    if gap(high) <= 0:
        return high
    if gap(low) >= 0:
        return low
    return float(brentq(gap, low, high, xtol=0.05))


def case_sizes(case: dict[str, Any]) -> dict[str, Any]:
    """Polygon sizes for one column of crack_depth.py, for cracks as deep as the tensile zone and for fixed depths."""
    zi = np.array(case["profile"]["z_m"])
    peak = np.array(case["profile"]["peak_MPa"]) * 1e6
    # Dry ground above the ice carries no stress.
    z = np.concatenate([[0.0], zi]) if zi[0] > 0 else zi
    before = np.concatenate([[0.0], peak]) if zi[0] > 0 else peak
    row: dict[str, Any] = {k: case[k] for k in ("latitude", "obliquity", "ice_depth_m", "peak_stress_MPa")}
    row["sizes"] = []
    for strength in STRENGTH_PA:
        zone = next(c["tensile_zone_m"] for c in case["cracks"] if c["strength_MPa"] == strength / 1e6)
        for label, depth in (("tensile zone", max(zone, float(zi[0]) + 0.05)), ("2 m", 2.0), ("4 m", 4.0), ("7 m", 7.0)):
            size = polygon_size(z, before, depth, strength, POISSON)
            row["sizes"].append({"strength_MPa": strength / 1e6, "crack": label, "crack_depth_m": round(depth, 2), "polygon_m": None if size is None else round(size, 1)})
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--inputs", type=Path, nargs="+", default=[DATA / "crack_depth_phoenix.json", DATA / "crack_depth_40n.json"])
    parser.add_argument("--out", type=Path, default=DATA / "polygon_stress.json")
    args = parser.parse_args()
    sets = []
    for path in args.inputs:
        if not path.is_file():
            parser.error(f"{path} is missing: run crack_depth.py first (see the README)")
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
        rows = [case_sizes(c) for c in data["cases"] if c["rheology"] == "ice flow law"]
        for r in rows:
            print(r["latitude"], r["obliquity"], r["ice_depth_m"], r["peak_stress_MPa"], [(s["strength_MPa"], s["crack"], s["polygon_m"]) for s in r["sizes"]], flush=True)
        sets.append({"input": path.name, "albedo": data.get("albedo"), "thermal_inertia": data.get("thermal_inertia"), "cases": rows})
    result = {
        "note": "Polygon width at which the centre's peak stress equals the strength; elastic relief of crack_depth.py's stress.",
        "poisson": POISSON,
        "widths_searched_m": list(WIDTHS_M),
        "published_phoenix": PUBLISHED,
        "sets": sets,
    }
    with args.out.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
