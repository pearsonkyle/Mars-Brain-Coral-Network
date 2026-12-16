"""Write ``story/data/ice_by_image.csv.gz`` and ``story/data/ice_exposures_hirise.csv``: ground-ice evidence per image.

For every searched HiRISE image between 60°S and 60°N (``site/public/data/results.json``):

* **SWIM 2.0 single-dataset ice consistency** (Morgan et al. 2021; -1 against ice, +1 for ice), each at the
  image (mean within 3 km) and in a ring 10–30 km out (mean), so the image can be set against its
  surroundings:
  ``n`` neutron (Pathare et al. 2018 lower-layer water-equivalent hydrogen, rescaled), ``rs`` SHARAD surface
  power (low power, low density in the top ~5 m), ``rd`` SHARAD dielectric constant above a subsurface
  reflector (only where one was mapped), ``t`` TES/THEMIS thermal layering, ``g`` geomorphology.
  Grid: 2.96 km pixels; the neutron map's real footprint is ~500 km, so its ring and centre are the same.
* **Odyssey GRS water** (Boynton et al. 2007): H₂O weight % in 2° bins (unsmoothed, with its 1σ) and the
  team's 10°-boxcar map on 5° bins. Footprint ~500 km: a regional value, never a property of one image.
* **Ice exposed at the surface**: HiRISE observations whose titles say they image ice exposed by a new impact
  or in a scarp (``brainterrain.ice.classify_exposure_title``), merged into sites within 5 km; per image the
  distance to the nearest such site and the count within 100 and 300 km.

Inputs (``story/fetch_ice_inputs.py`` downloads them):

* ``SWIM2_N.tif``, ``SWIM2_RS.tif``, ``SWIM2_RD.tif``, ``SWIM2_T.tif``, ``SWIM2_G.tif`` from
  https://swim.psi.edu/SWIM2Products.php (Global, Datasets, GeoTIFF)
* ``h2o_2x2.tab``, ``h2o_sr_5x5.tab`` from the PDS Geosciences Node, ODY-M-GRS-5-ELEMENTS-V1.0

Usage::

    python story/sample_ice.py --swim2 DIR --grs DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from brainterrain.ice import (
    classify_exposure_title,
    cluster_sites,
    count_within,
    disc_ring_sample,
    grid_lookup,
    nearest_km,
    ring_offsets,
)

MARS_RADIUS_M = 3396190.0
SWIM2_LAYERS = ("N", "RS", "RD", "T", "G")
# 0 means "no evidence" in these three (no reflector mapped, no thermal model match, no landforms mapped):
# left out of the means, and the share of the ring that has a value is kept as ``*_ring_cover``.
ZERO_IS_NO_DATA = {"RD", "T", "G"}
DISC_KM = 3.0
RING_KM = (10.0, 30.0)
MAX_ABS_LAT = 60.0
SITE_MERGE_KM = 5.0
COUNT_RADII_KM = (100.0, 300.0)


def load_images() -> pd.DataFrame:
    with (ROOT / "site" / "public" / "data" / "results.json").open() as f:
        raw = json.load(f)
    c = raw["columns"]
    df = pd.DataFrame({k: c[k] for k in ("id", "lat", "lon", "status", "title")})
    df["status"] = [
        raw["statuses"][s] if isinstance(s, int) else s for s in df["status"]
    ]
    return df


def read_grs(path: Path) -> pd.DataFrame:
    """A GRS element table: lat, lon, concentration (wt %), sigma; 9999.999 is no data."""
    if not path.exists():
        raise SystemExit(f"missing {path}")
    t = pd.read_csv(path, sep=r"\s+", header=None)
    t = t.iloc[:, :4]
    t.columns = ["lat", "lon", "value", "sigma"]
    for c in ("value", "sigma"):
        t.loc[t[c] > 9999, c] = np.nan
    return t


def exposure_sites(images: pd.DataFrame) -> pd.DataFrame:
    """HiRISE ice-exposure observations merged into sites; the site keeps its firmest kind."""
    kind = images["title"].map(classify_exposure_title)
    e = images[kind.notna()].assign(kind=kind[kind.notna()]).reset_index(drop=True)
    e["site"] = cluster_sites(e["lat"], e["lon"], SITE_MERGE_KM)
    rank = {"impact": 0, "scarp": 1, "impact_possible": 2, "scarp_possible": 3}
    e["rank"] = e["kind"].map(rank)
    rows = []
    for s, g in e.groupby("site"):
        g = g.sort_values("rank")
        rows.append(
            {
                "site": int(s),
                "lat": round(float(g["lat"].mean()), 4),
                "lon": round(float(np.mod(g["lon"], 360).mean()), 4),
                "kind": g["kind"].iloc[0],
                "n_images": len(g),
                "first_image": g["id"].min(),
                "title": g["title"].iloc[0],
            }
        )
    return pd.DataFrame(rows)


def ring_size(lats: np.ndarray, pixel_km: float) -> np.ndarray:
    """Pixels in the ring at each latitude (as ``disc_ring_sample`` builds it, per 0.5 degree)."""
    keys = np.round(lats / 0.5) * 0.5
    size = {k: len(ring_offsets(pixel_km, k, *RING_KM)[0]) for k in np.unique(keys)}
    return np.array([size[k] for k in keys], dtype=float)


def main() -> None:
    import rasterio

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--swim2", type=Path, required=True, help="folder with SWIM2_{N,RS,RD,T,G}.tif"
    )
    ap.add_argument(
        "--grs",
        type=Path,
        required=True,
        help="folder with h2o_2x2.tab and h2o_sr_5x5.tab",
    )
    ap.add_argument(
        "--out", type=Path, default=ROOT / "story" / "data" / "ice_by_image.csv.gz"
    )
    ap.add_argument(
        "--exposures",
        type=Path,
        default=ROOT / "story" / "data" / "ice_exposures_hirise.csv",
    )
    args = ap.parse_args()
    for layer in SWIM2_LAYERS:
        if not (args.swim2 / f"SWIM2_{layer}.tif").exists():
            raise SystemExit(f"missing {args.swim2 / f'SWIM2_{layer}.tif'}")

    allimg = load_images()
    sites = exposure_sites(allimg)
    sites.to_csv(args.exposures, index=False)
    print(
        f"wrote {args.exposures}: {len(sites)} exposure sites from {sites['n_images'].sum()} images"
    )

    df = allimg[allimg["lat"].abs() <= MAX_ABS_LAT].reset_index(drop=True)
    lon180 = ((df["lon"].to_numpy(float) + 180) % 360) - 180
    x = np.deg2rad(lon180) * MARS_RADIUS_M
    y = np.deg2rad(df["lat"].to_numpy(float)) * MARS_RADIUS_M
    for layer in SWIM2_LAYERS:
        with rasterio.open(args.swim2 / f"SWIM2_{layer}.tif") as r:
            arr = r.read(1)
            pixel_km = abs(r.transform.a) / 1000.0
            rows, cols = (
                np.asarray(v) for v in rasterio.transform.rowcol(r.transform, x, y)
            )
        zero = layer in ZERO_IS_NO_DATA

        def nodata(a: np.ndarray, zero: bool = zero) -> np.ndarray:
            bad = (a < -1.0001) | (a > 1.0001)
            return bad | (a == 0) if zero else bad

        centre, ring, n_ring = disc_ring_sample(
            arr,
            rows,
            cols,
            df["lat"].to_numpy(float),
            pixel_km=pixel_km,
            disc_km=DISC_KM,
            ring_km=RING_KM,
            nodata=nodata,
            ring_stat=np.mean,
        )
        key = layer.lower()
        df[f"{key}_site"] = centre
        df[f"{key}_ring"] = ring
        if zero:
            df[f"{key}_ring_cover"] = n_ring / ring_size(
                df["lat"].to_numpy(float), pixel_km
            )
        print(f"SWIM2 {layer}: {np.isfinite(centre).sum()} images with a value")

    g2 = read_grs(args.grs / "h2o_2x2.tab")
    g5 = read_grs(args.grs / "h2o_sr_5x5.tab")
    df["grs_h2o_2deg"] = grid_lookup(
        g2[["lat", "lon", "value"]], 2.0, df["lat"], df["lon"]
    )
    df["grs_h2o_2deg_sigma"] = grid_lookup(
        g2[["lat", "lon", "sigma"]].rename(columns={"sigma": "value"}),
        2.0,
        df["lat"],
        df["lon"],
    )
    df["grs_h2o_5deg_smooth"] = grid_lookup(
        g5[["lat", "lon", "value"]], 5.0, df["lat"], df["lon"]
    )

    firm = sites[sites["kind"].isin(["impact", "scarp"])]
    for name, s in (("exposure", firm), ("impact", sites[sites["kind"] == "impact"])):
        d, _ = nearest_km(df["lat"], df["lon"], s["lat"], s["lon"])
        df[f"{name}_nearest_km"] = d
    for rad in COUNT_RADII_KM:
        df[f"exposures_within_{int(rad)}km"] = count_within(
            df["lat"], df["lon"], firm["lat"], firm["lon"], rad
        )

    cols = [c for c in df.columns if c not in ("lat", "lon", "status", "title")]
    out = df[cols].copy()
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(4)
    out.to_csv(args.out, index=False, compression={"method": "gzip", "mtime": 0})
    print(f"wrote {args.out}: {len(out)} images")


if __name__ == "__main__":
    main()
