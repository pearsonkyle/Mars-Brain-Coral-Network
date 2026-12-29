"""OMEGA (Mars Express) at the vetted images: each place against its neighbouring region.

OMEGA's global maps (Ody et al. 2012; 40 pixels per degree, about 1.5 km) cannot resolve a HiRISE image, so the
question here is regional: is the ground at brain coral images different from the ground 60 to 180 km around
them, more than at images a person rejected, and more than at random places of the same latitudes?

Per vetted image and map: the median within 0.25 degrees (15 km) minus the median of the ring from 1 to 3
degrees. Controls: the rejected images, and for every image ten places at its latitude and random longitudes.
The latitude bands table is the positive control: what the same maps read on the polar cap. The olivine maps
are left out: they hold values at too few of these places to compare.

  story/data/omega/sites.csv        per image and map: value, ring, difference
  story/data/omega/summary.csv      per map and group: median difference, bootstrap 95% range, sign test
  story/data/omega/bands.csv        per map: median by latitude band (polar ice against the mid-latitudes)
  story/data/omega/hydrous.csv      distance to the nearest hydrous mineral detection (Carter et al. 2013)
  story/figures/fig_omega_regions.*

The maps are fetched from the PDS Geosciences Node's copy of ESA's archive (207 MB each) into --cache.

    python story/make_omega.py --cache /tmp/omega
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))
sys.path.insert(0, str(ROOT / "story"))

from brainterrain import omega

ARCHIVE = "https://pds-geosciences.wustl.edu/mex/mex-m-omega-5-ddr-global-maps-v1/mexomg_2000/data"
MAPS = {
    "albedo_r1080": ("albedo/albedo_r1080_equ_map", "Albedo at 1.08 µm", 100, "% reflectance"),
    "ferric_bd530": ("ferric/ferric_bd530_equ_map", "Ferric oxide\n(0.53 µm band)", 100, "% band depth"),
    "ferric_nnphs": ("ferric/ferric_nnphs_equ_map", "Nanophase ferric\noxide (dust)", 1, "index"),
    "pyroxene_bd2000": ("pyroxene/pyroxene_bd2000_equ_map", "Pyroxene\n(2 µm band)", 100, "% band depth"),
}
SITES = ROOT / "story" / "data" / "vetted_sites_thermal_inertia.csv"
OUT = ROOT / "story" / "data" / "omega"
DISC, RING = 0.25, (1.0, 3.0)
BANDS = [("30-50 N (brain coral latitudes)", 30, 50), ("30-50 S", -50, -30), ("60-75 N", 60, 75),
         ("80-90 N (polar cap)", 80, 90)]
GROUPS = {"yes": "Confirmed brain coral", "maybe": "Maybe", "no": "Rejected (control)",
          "random": "Random places, same latitudes"}


def fetch(name: str, cache: Path) -> tuple[dict, np.ndarray]:
    """One global map: its label and the scaled values (NaN where OMEGA has none)."""
    path = MAPS[name][0]
    stem = path.rsplit("/", 1)[1]
    for ext in ("lbl", "img"):
        f = cache / f"{stem}.{ext}"
        if not f.exists():
            with urllib.request.urlopen(f"{ARCHIVE}/{path}.{ext}", timeout=900) as r, open(f, "wb") as out:
                while chunk := r.read(1 << 22):
                    out.write(chunk)
    lab = omega.parse_map_label((cache / f"{stem}.lbl").read_text(encoding="latin-1"))
    raw = np.fromfile(cache / f"{stem}.img", dtype="<i2")
    if raw.size != lab["LINES"] * lab["LINE_SAMPLES"]:
        raise SystemExit(f"{stem}.img is incomplete: delete it and run again")
    return lab, omega.scale(raw.reshape(lab["LINES"], lab["LINE_SAMPLES"]), lab)


def read_sites(path: Path) -> pd.DataFrame:
    t = pd.read_csv(path)
    if not {"name", "lat", "lon", "vetting"} <= set(t.columns):
        raise SystemExit(f"{path.name}: needs name, lat, lon, vetting")
    if not t["lat"].between(-90, 90).all() or not t["lon"].between(-180, 360).all():
        raise SystemExit(f"{path.name}: latitude or longitude out of range")
    if not t["vetting"].isin(["yes", "maybe", "no"]).all():
        raise SystemExit(f"{path.name}: vetting must be yes, maybe or no")
    return t[["name", "lat", "lon", "vetting"]]


def random_places(sites: pd.DataFrame, per_site: int = 10, seed: int = 0) -> pd.DataFrame:
    """For every image, places at its latitude and random longitudes: what any ground of that latitude reads."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "name": [f"random_{i}_{k}" for i in range(len(sites)) for k in range(per_site)],
        "lat": np.repeat(sites["lat"].to_numpy(), per_site),
        "lon": rng.uniform(0, 360, len(sites) * per_site),
        "vetting": "random",
    })


def measure(values: np.ndarray, grid: omega.MapGrid, places: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for p in places.itertuples():
        here = omega.disc_median(values, grid, p.lat, p.lon, DISC)
        ring = omega.ring_median(values, grid, p.lat, p.lon, *RING)
        rows.append({"name": p.name, "lat": p.lat, "lon": p.lon, "vetting": p.vetting, "value": here, "ring": ring,
                     "difference": here - ring})
    return pd.DataFrame(rows)


def summarise(t: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Per map and group: median difference with a bootstrap 95% range, and the share of places above their ring."""
    rng = np.random.default_rng(seed)
    rows = []
    for (m, g), d in t.dropna(subset=["difference"]).groupby(["map", "vetting"]):
        x = d["difference"].to_numpy()
        boot = np.median(rng.choice(x, (2000, x.size)), axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"map": m, "group": g, "places": x.size, "median_value": d["value"].median(),
                     "median_difference": float(np.median(x)), "lo": lo, "hi": hi, "share_above_ring": (x > 0).mean()})
    return pd.DataFrame(rows)


def bands(values: np.ndarray, grid: omega.MapGrid) -> list[dict]:
    lats, _ = grid.centres()
    rows = []
    for name, lo, hi in BANDS:
        v = values[(lats >= lo) & (lats < hi)]
        rows.append({"band": name, "median": float(np.nanmedian(v)), "coverage": float(np.isfinite(v).mean())})
    return rows


def hydrous(cache: Path, places: pd.DataFrame) -> pd.DataFrame:
    """Distance from each place to the nearest hydrous mineral detection of Carter et al. (2013)."""
    f = cache / "hydrous_sites_geo_map.csv"
    if not f.exists():
        urllib.request.urlretrieve(f"{ARCHIVE}/hydrous/hydrous_sites_geo_map.csv", f)
    h = pd.read_csv(f, header=None, usecols=[0, 1], names=["lon", "lat"])
    d = omega.nearest_distance(places["lat"], places["lon"], h["lat"], h["lon"])
    return places.assign(nearest_hydrous_deg=d)[["name", "lat", "lon", "vetting", "nearest_hydrous_deg"]]


def figure(summary: pd.DataFrame) -> None:
    import make_crism as mc
    import matplotlib.pyplot as plt

    mc._style()
    order = list(GROUPS)
    colour = {**mc.COLOR, "random": "#8a8a8a"}
    fig, axes = plt.subplots(1, len(MAPS), figsize=(7.2, 2.3), sharey=True, constrained_layout=True)
    for ax, (m, (_, title, k, unit)) in zip(axes, MAPS.items(), strict=True):
        g = summary[summary["map"] == m].set_index("group")
        ax.axvline(0, color="#c2c2c2", lw=0.8)
        for i, grp in enumerate(order):
            if grp not in g.index:
                continue
            r = g.loc[grp]
            ax.plot([r["lo"] * k, r["hi"] * k], [i, i], color="#c2c2c2", lw=3, solid_capstyle="round")
            ax.plot(r["median_difference"] * k, i, "o", ms=5, color=colour[grp], mec="white", mew=0.7)
        ax.set_title(title, fontsize=7.5, loc="left", color=mc.INK)
        ax.set_xlabel(f"Place − region\n({unit})", fontsize=6.5)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.tick_params(labelsize=6.5, length=0)
        ax.grid(axis="x", color=mc.GRID, lw=0.5)
    axes[0].set_yticks(range(len(order)), [GROUPS[g] for g in order], fontsize=7)
    axes[0].invert_yaxis()
    fig.suptitle("OMEGA: brain coral images against the ground 60 to 180 km around them\n"
                 "Median within 15 km minus the median of the surrounding ring; bars are the 95% range of the median",
                 fontsize=8.5, x=0.01, ha="left")
    mc._save(fig, "fig_omega_regions", summary)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    sites = read_sites(SITES)
    places = pd.concat([sites, random_places(sites)], ignore_index=True)
    out, band_rows = [], []
    for m in MAPS:
        lab, values = fetch(m, a.cache)
        grid = omega.MapGrid(lab["LINES"], lab["LINE_SAMPLES"], lab["MAP_RESOLUTION"])
        out.append(measure(values, grid, places).assign(map=m))
        band_rows += [{"map": m, **b} for b in bands(values, grid)]
        print(m, "measured", flush=True)
    t = pd.concat(out, ignore_index=True)
    t[t["vetting"] != "random"].to_csv(OUT / "sites.csv", index=False, float_format="%.5g")
    summary = summarise(t)
    summary.to_csv(OUT / "summary.csv", index=False, float_format="%.4g")
    pd.DataFrame(band_rows).to_csv(OUT / "bands.csv", index=False, float_format="%.4g")
    h = hydrous(a.cache, places)
    h[h["vetting"] != "random"].to_csv(OUT / "hydrous.csv", index=False, float_format="%.4g")
    print(summary.to_string(index=False))
    print(pd.DataFrame(band_rows).pivot(index="map", columns="band", values="median").round(4).to_string())
    print(h.groupby("vetting")["nearest_hydrous_deg"].describe()[["count", "25%", "50%", "75%"]].round(2).to_string())
    if not a.no_figures:
        figure(summary)


if __name__ == "__main__":
    main()
