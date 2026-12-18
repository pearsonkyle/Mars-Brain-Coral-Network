"""Cell size against the climate model's ice-table depth at each place.

Mellon et al. (2008): thermal contraction polygons are 3–6 m over ice 2–6 cm down, about 20 m over ice a
little deeper than 10 cm, and do not form once ice is deeper than about 20 cm. If brain coral's cells are such
polygons, they should be wider where the ice table sits deeper.

The ice-table depth comes from the climate repository (Mars-Liquid-Water-Climatology,
``data/results/ice_table_elevation.npz``, ``scripts/run_ice_elevation.py``): the equilibrium depth on a grid of
latitude, elevation and obliquity, for perihelion at Ls 251° (today) and 71°. Nothing is modelled here; each
image is read off that grid at its latitude and MOLA elevation, and images within 5 km are joined into one
place (median wavelength and depth), as the ground-ice thread does.

    python cellsize/ice_depth.py --climate-npz ../Mars-Liquid-Water-Climatology/data/results/ice_table_elevation.npz
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from brainterrain.ice import cluster_sites

OUT = ROOT / "cellsize" / "results"
PLACE_KM = 5.0
LAT_BAND_DEG = 2.5  # shuffles within these bands keep latitude's share out (ground-ice thread's test)
ELEV_BAND_M = 500.0
MELLON_20M_DEPTH_M = (
    0.10,
    0.20,
)  # ice-table depth for about 20 m polygons (Mellon et al. 2008)


def bilinear(
    table: np.ndarray, ax0: np.ndarray, ax1: np.ndarray, x0: float, x1: float
) -> float:
    """``table[i, j]`` on axes ``ax0`` (rows) and ``ax1`` (columns), both increasing, at (x0, x1).

    nan outside the grid or where any of the four corners is nan (no stable ice there).
    """
    ax0, ax1 = np.asarray(ax0, float), np.asarray(ax1, float)
    if not (ax0[0] <= x0 <= ax0[-1] and ax1[0] <= x1 <= ax1[-1]):
        return math.nan
    i = min(int(np.searchsorted(ax0, x0, side="right")) - 1, len(ax0) - 2)
    j = min(int(np.searchsorted(ax1, x1, side="right")) - 1, len(ax1) - 2)
    fi = (x0 - ax0[i]) / (ax0[i + 1] - ax0[i])
    fj = (x1 - ax1[j]) / (ax1[j + 1] - ax1[j])
    c = table[i : i + 2, j : j + 2]
    if np.isnan(c).any():
        return math.nan
    w = np.array([[(1 - fi) * (1 - fj), (1 - fi) * fj], [fi * (1 - fj), fi * fj]])
    return float((c * w).sum())


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def perm_p(x: np.ndarray, y: np.ndarray, n: int = 5000, seed: int = 0) -> float:
    """Two-sided permutation p of Spearman's rho."""
    rng = np.random.default_rng(seed)
    r0 = abs(spearman(x, y))
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    hits = sum(
        abs(np.corrcoef(rx, rng.permutation(ry))[0, 1]) >= r0 - 1e-12 for _ in range(n)
    )
    return (hits + 1) / (n + 1)


def band_perm_p(
    x: np.ndarray,
    y: np.ndarray,
    band_of: np.ndarray,
    width: float,
    n: int = 5000,
    seed: int = 0,
) -> float:
    """Two-sided permutation p of Spearman's rho with ``x`` shuffled only within bands of ``band_of``.

    Bands are ``width`` wide (e.g. 2.5 degrees of latitude). What survives is the part of the relation that the
    banding variable does not already carry.
    """
    if not width > 0:
        raise ValueError("band width must be positive")
    rng = np.random.default_rng(seed)
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    r0 = abs(float(np.corrcoef(rx, ry)[0, 1]))
    groups = [
        np.flatnonzero(b == u)
        for b in [np.floor(np.asarray(band_of, float) / width)]
        for u in np.unique(b)
    ]
    hits = 0
    for _ in range(n):
        sx = rx.copy()
        for g in groups:
            sx[g] = rx[rng.permutation(g)]
        hits += abs(np.corrcoef(sx, ry)[0, 1]) >= r0 - 1e-12
    return (hits + 1) / (n + 1)


def loglog_slope(
    x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    """d ln y / d ln x by least squares, with a bootstrap 95% interval."""
    lx, ly = np.log(x), np.log(y)
    b = float(np.polyfit(lx, ly, 1)[0])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        k = rng.integers(0, len(lx), len(lx))
        if np.ptp(lx[k]) > 0:
            bs.append(np.polyfit(lx[k], ly[k], 1)[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"slope": round(b, 3), "lo": round(float(lo), 3), "hi": round(float(hi), 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--climate-npz",
        type=Path,
        required=True,
        help="ice_table_elevation.npz of the climate repository",
    )
    args = ap.parse_args()
    if not args.climate_npz.exists():
        ap.error(f"{args.climate_npz} not found")
    g = np.load(args.climate_npz)
    z, lat_ax, obl_ax, el_ax, peri_ax = (
        g["z_ice"],
        g["lat"],
        g["obliquity"],
        g["elevation"],
        g["ls_perihelion"],
    )
    img = pd.read_csv(OUT / "images.csv")
    img = img[img["measured"] & img["elev_m"].notna()].reset_index(drop=True)
    img["place"] = cluster_sites(img["lat"], img["lon360"], PLACE_KM)
    rows = []
    for p, peri in enumerate(peri_ax):
        for k, obl in enumerate(obl_ax):
            dep = np.array(
                [
                    bilinear(z[p, k], el_ax, lat_ax, r.elev_m, r.lat)
                    for r in img.itertuples()
                ]
            )
            rows.append(
                img.assign(
                    ls_perihelion=float(peri), obliquity=float(obl), ice_depth_m=dep
                )
            )
    t = pd.concat(rows, ignore_index=True)
    t[
        [
            "id",
            "place",
            "lat",
            "lon360",
            "elev_m",
            "region",
            "wavelength_m",
            "ls_perihelion",
            "obliquity",
            "ice_depth_m",
        ]
    ].to_csv(OUT / "ice_depth.csv", index=False)
    cases = []
    for (peri, obl), gg in t.groupby(["ls_perihelion", "obliquity"]):
        pl = gg.groupby("place").agg(
            wavelength_m=("wavelength_m", "median"),
            ice_depth_m=("ice_depth_m", "median"),
            region=("region", "first"),
            lat=("lat", "median"),
            elev_m=("elev_m", "median"),
        )
        ok = pl[np.isfinite(pl["ice_depth_m"]) & (pl["ice_depth_m"] > 0)]
        if len(ok) < 20 or len(ok) < 0.9 * len(
            pl
        ):  # ice stable at under nine places in ten: skip the case
            cases.append(
                {
                    "ls_perihelion": peri,
                    "obliquity": obl,
                    "places_with_ice": len(ok),
                    "places": len(pl),
                }
            )
            continue
        mens = ok[ok["region"].str.startswith("Deuteronilus")]
        x, y = ok["ice_depth_m"].to_numpy(), ok["wavelength_m"].to_numpy()
        cases.append(
            {
                "ls_perihelion": peri,
                "obliquity": obl,
                "places": len(pl),
                "places_with_ice": len(ok),
                "depth_median_m": round(float(np.median(x)), 3),
                "depth_p10_m": round(float(np.quantile(x, 0.1)), 3),
                "depth_p90_m": round(float(np.quantile(x, 0.9)), 3),
                "rho": round(spearman(x, y), 3),
                "p": round(perm_p(x, y), 4),
                "p_within_lat_bands": round(
                    band_perm_p(x, y, ok["lat"].to_numpy(), LAT_BAND_DEG), 4
                ),
                "p_within_elev_bands": round(
                    band_perm_p(x, y, ok["elev_m"].to_numpy(), ELEV_BAND_M), 4
                ),
                "rho_mensae": round(
                    spearman(
                        mens["ice_depth_m"].to_numpy(), mens["wavelength_m"].to_numpy()
                    ),
                    3,
                ),
                "places_mensae": len(mens),
                "loglog": loglog_slope(x, y),
                "median_in_mellon_20m_range": bool(
                    MELLON_20M_DEPTH_M[0] <= np.median(x) <= MELLON_20M_DEPTH_M[1]
                ),
            }
        )
    pl_all = img.groupby("place")
    summary = {
        "source": f"{args.climate_npz.name} (Mars-Liquid-Water-Climatology); cellsize/results/images.csv",
        "images": len(img),
        "places": int(pl_all.ngroups),
        "place_km": PLACE_KM,
        "rho_elevation_places": round(
            spearman(
                pl_all["elev_m"].median().to_numpy(),
                pl_all["wavelength_m"].median().to_numpy(),
            ),
            3,
        ),
        "rho_latitude_places": round(
            spearman(
                pl_all["lat"].median().to_numpy(),
                pl_all["wavelength_m"].median().to_numpy(),
            ),
            3,
        ),
        "mellon_20m_depth_m": list(MELLON_20M_DEPTH_M),
        "lat_band_deg": LAT_BAND_DEG,
        "elev_band_m": ELEV_BAND_M,
        "cases": cases,
    }
    (OUT / "ice_depth_summary.json").write_text(json.dumps(summary, indent=1))
    for c in cases:
        print(json.dumps(c))


if __name__ == "__main__":
    main()
