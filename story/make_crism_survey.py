"""CRISM's multispectral survey (MRDR map tiles, 181 m a pixel) at every vetted image with a classifier mask.

The targeted scenes of make_crism.py cover 18 images. The survey's map tiles (MRO-M-CRISM-5-RDR-MULTISPECTRAL-V1.0,
version 4 of 2023: 5 degree bins at 327 pixels a degree, with the same 60 summary parameters) cover most of the
planet in strips about 10 km wide, at ten times coarser pixels and 72 instead of 489 channels. Per image:

1. find the tile whose bin holds the image centre (labels of the tiles in its latitude row),
2. read only the rows of each parameter that cross the image (one byte range each),
3. give every classifier tile its survey pixel, and every survey pixel the share of its tiles that is brain coral,
4. move the survey by the whole-pixel shift that best matches HiRISE brightness,
5. compare pixels that are mostly brain coral with the rest, and with the same outline moved elsewhere.

Writes story/data/crism/survey_inside_outside.csv, survey_summary.csv and fig_crism_survey.png.

    python story/make_crism_survey.py --cache /tmp/crism_survey
"""

from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))
sys.path.insert(0, str(ROOT / "story"))

import make_crism as mc
from brainterrain import crism, mms, pds

ARCHIVE = "https://pds-geosciences.wustl.edu/mro/mro-m-crism-5-rdr-multispectral-v1/mrocr_3201/mrdr"
VETTED = ROOT / "story" / "data" / "vetted_sites_thermal_inertia.csv"
OUT = ROOT / "story" / "data" / "crism"
PARAMS = ["R770", "RBR", "BD530_2", "ISLOPE1", "BD1500_2", "BD1900_2", "BD1900R2", "BD3000", "D2300", "BD2210_2",
          "SINDEX2", "OLINDEX3", "LCPINDEX2", "HCPINDEX2"]
# figure panels: parameter, title, factor on the values, unit
PANELS = [("BD1900R2", "1.9 µm bound water", 100, "% band depth"), ("BD3000", "3 µm water (any form)", 100, "% band depth"),
          ("BD1500_2", "1.5 µm water ice", 100, "% band depth"), ("D2300", "2.3 µm Fe/Mg clays", 100, "% drop"),
          ("R770", "Brightness at 0.77 µm", 100, "% reflectance"), ("RBR", "Red / blue ratio", 1, "ratio")]
OVERLAYS = ["BD1900R2", "BD3000", "BD1500_2", "D2300", "R770", "RBR"]
SITE = ROOT / "site" / "public" / "data" / "survey"
MARGIN = 8  # rows read beyond the image, for the shift search
REACH = (5, 5)  # shift search, in survey pixels (0.9 km)
MIN_PIXELS = 12  # on each side, with data
INSIDE = 0.5  # share of a pixel's tiles that is brain coral for it to count as brain coral
N_NULL = 200


def tile_index(cache: Path, ex: Any) -> pd.DataFrame:
    """Every summary-product tile of the archive: folder, name, and the latitude its name carries."""
    f = cache / "tiles.csv"
    if f.exists():
        return pd.read_csv(f)
    top = ex.get(f"{ARCHIVE}/").decode("latin-1")
    rows = []
    for mc_dir in sorted(set(re.findall(r"/mrdr/(mc\d\d)/", top))):
        page = ex.get(f"{ARCHIVE}/{mc_dir}/").decode("latin-1")
        for name in sorted(set(re.findall(r"(t\d{4}_mrrsu_\d\d[ns]\d{3}_\d{4}_\d)\.lbl", page))):
            m = re.match(r"t(\d{4})_mrrsu_(\d\d)([ns])(\d{3})", name)
            rows.append({"folder": mc_dir, "tile": name, "lat": int(m.group(2)) * (1 if m.group(3) == "n" else -1),
                         "lon": int(m.group(4))})
    t = pd.DataFrame(rows)
    t.to_csv(f, index=False)
    return t


def find_tile(lat: float, lon: float, tiles: pd.DataFrame, cache: Path, ex: Any) -> tuple[str, dict[str, Any]] | None:
    """The tile whose bin holds the point: labels of the tiles named for its latitude row, nearest longitude first."""
    row = tiles[(tiles["lat"] - lat).abs() <= 2.6]
    order = ((row["lon"] - lon + 180) % 360 - 180).abs().sort_values().index[:4]
    for i in order:
        r = tiles.loc[i]
        url = f"{ARCHIVE}/{r['folder']}/{r['tile']}"
        lab = crism.parse_mtrdr_label(ex.cached(f"{url}.lbl", cache / f"{r['tile']}.lbl").decode("latin-1"))
        if crism.tile_covers(lab, lat, lon):
            return url, lab
    return None


def site(
    obs: str, tiles: pd.DataFrame, cache: Path, ex: Any, rng: np.random.Generator
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]] | str:
    from PIL import Image

    label = ex.cached(f"{ex.HIRISE}/RDR/{ex.hirise_dir(obs)}/{obs}_RED.LBL", cache / f"{obs}_RED.LBL")
    hg = pds.HiriseGeometry.from_label(label.decode("latin-1"))
    brain, valid, thumb = ex.repo_mask(obs, cache)
    shape = brain.shape
    tile_px = round(hg.lines / shape[0])
    lat0, lon0 = (float(x) for x in hg.pixel_to_latlon(hg.lines / 2, hg.samples / 2))
    found = find_tile(lat0, lon0, tiles, cache, ex)
    if found is None:
        return "no survey tile"
    url, lab = found
    ty, tx = np.mgrid[0:shape[0], 0:shape[1]]
    la, lo = hg.pixel_to_latlon((ty.ravel() + 0.5) * tile_px, (tx.ravel() + 0.5) * tile_px)
    cl, cs = crism.geometry(lab).latlon_to_pixel(la, lo)
    cl, cs = np.rint(cl).astype(int), np.rint(cs).astype(int)  # 1-based, as the label counts
    row0, row1 = max(int(cl.min()) - 1 - MARGIN, 0), min(int(cl.max()) + MARGIN, lab["LINES"])
    if row1 - row0 < 4 or cs.min() < 1 + REACH[1] or cs.max() > lab["LINE_SAMPLES"] - REACH[1]:
        return "at a tile's edge"

    def band(p: str) -> np.ndarray:
        f = cache / f"{obs}_{p}.npy"
        if not f.exists():
            rows = crism.read_rows(ex.http_range(f"{url}.img"), lab["bands"].index(p), lab["LINES"], lab["LINE_SAMPLES"],
                                   row0, row1)
            np.save(f, rows)
        return crism.clean(np.load(f))

    with ThreadPoolExecutor(3) as pool:
        data = dict(zip(PARAMS, pool.map(band, PARAMS), strict=True))
    first = row0 + 1  # the label's line number of the first row read
    v = valid.ravel()
    ones = np.ones(v.size, bool)
    px = mms.pixel_shares(cl, cs, ones, v, first, row1 - row0, samples=lab["LINE_SAMPLES"])
    if not len(px["line"]):
        return "no pixels"
    key = cl.astype(np.int64) * 10_000 + cs
    order = {k: i for i, k in enumerate(px["line"] * 10_000 + px["sample"])}
    idx = np.array([order.get(k, -1) for k in key])
    bright = np.asarray(Image.fromarray(thumb).convert("L").resize((shape[1], shape[0]), Image.BOX), float).ravel()
    ok = v & (idx >= 0)
    ref = np.bincount(idx[ok], bright[ok], minlength=len(px["line"])) / np.maximum(px["tiles"], 1)
    full = px["tiles"] >= 0.5 * np.median(px["tiles"])
    has = np.isfinite(data["R770"][px["line"] - first, px["sample"] - 1])
    if (full & has).sum() < 2 * MIN_PIXELS:
        return "survey strips miss the image"
    try:
        reg = mms.best_shift(px["line"][full], px["sample"][full], ref[full], data["R770"], first, reach=REACH, min_share=0.3)
    except ValueError:
        return "survey strips miss the image"
    # At 181 m the match with HiRISE has a broad peak (albedo varies over kilometres), so the peak is taken
    # whenever the match is clear at all; a scene without one is measured where its label puts it and left out
    # of the summary.
    used = reg["r"] >= 0.3
    dl, ds = (reg["dline"], reg["dsample"]) if used else (0, 0)

    def pixels(mask: np.ndarray) -> dict[str, np.ndarray]:
        p = mms.pixel_shares(cl + dl, cs + ds, mask.ravel(), v, first, row1 - row0, samples=lab["LINE_SAMPLES"])
        keep = p["tiles"] >= 0.5 * np.median(p["tiles"])
        return {k: a[keep] for k, a in p.items()}

    p = pixels(brain)
    moved = [pixels(np.roll(brain, (int(rng.integers(shape[0])), int(rng.integers(shape[1]))), (0, 1)))
             for _ in range(N_NULL)]
    rows = []
    for name, a in data.items():
        val = a[p["line"] - first, p["sample"] - 1]
        good = np.isfinite(val)
        inside, rest = val[good & (p["share"] >= INSIDE)], val[good & (p["share"] < INSIDE)]
        if len(inside) < MIN_PIXELS or len(rest) < MIN_PIXELS:
            continue
        null = []
        for q in moved:
            x = a[q["line"] - first, q["sample"] - 1]
            x = x[np.isfinite(x) & (q["share"] >= INSIDE)]
            if len(x) >= MIN_PIXELS:
                null.append(np.median(x))
        if len(null) < 20:
            continue
        lo, mid, hi = np.percentile(null, [2.5, 50, 97.5])
        rows.append({
            "name": obs, "lat": lat0, "lon": lon0 % 360, "product": Path(url).name, "ls": np.nan, "factor": name,
            "brain_pixels": len(inside), "other_pixels": len(rest), "inside": float(np.median(inside)),
            "around": float(np.median(rest)), "random": float(mid), "random_lo": float(lo), "random_hi": float(hi),
            "difference": float(np.median(inside) - np.median(rest)),
            "registered": used, "dline": dl, "dsample": ds, "reg_r": reg["r"], "reg_r_zero": reg["r_zero"],
        })
    if not rows:
        return "too few pixels with data on one side"
    # each classifier tile's own survey pixel, for the map's image panel
    r, c = cl + dl - first, cs + ds - 1
    on = v & (r >= 0) & (r < row1 - row0) & (c >= 0) & (c < lab["LINE_SAMPLES"])
    grids = {}
    for name in OVERLAYS:
        g = np.full(v.size, np.nan)
        g[on] = data[name][r[on], c[on]]
        grids[name] = g.reshape(shape)
    return rows, grids


def run(cache: Path, only: list[str] | None = None, workers: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    cache.mkdir(parents=True, exist_ok=True)
    ex = mc.example()
    tiles = tile_index(cache, ex)
    t = pd.read_csv(VETTED)
    if only:
        t = t[t["name"].isin(only)]

    def one(s: Any) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, np.ndarray] | None]:
        if ex.mask_path(s.name) is None:
            return [], {"name": s.name, "vetting": s.vetting, "outcome": "no classifier mask"}, None
        ex.check_obs(s.name)
        rng = np.random.default_rng(int(re.sub(r"\D", "", s.name)))  # the same moved outlines whatever the order
        try:
            got = site(s.name, tiles, cache, ex, rng)
        except OSError as e:
            got = f"download failed ({type(e).__name__})"
        if isinstance(got, str):
            return [], {"name": s.name, "vetting": s.vetting, "outcome": got}, None
        rows, grids = got
        for r in rows:
            r["vetting"] = s.vetting
            r["mask"] = "search" if ex.mask_path(s.name).parent != ex.KIT_MASKS else "kit"
        outcome = "measured" if rows[0]["registered"] else "measured, not registered"
        print(f"{s.name} ({s.vetting}): {outcome}", flush=True)
        return rows, {"name": s.name, "vetting": s.vetting, "outcome": outcome}, grids

    with ThreadPoolExecutor(workers) as pool:
        done = list(pool.map(one, list(t.itertuples())))
    rows = [r for d in done for r in d[0]]
    grids = {d[1]["name"]: d[2] for d in done if d[2] is not None}
    return pd.DataFrame(rows), pd.DataFrame([d[1] for d in done]), grids


def summary(pl: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per parameter and vetting over places: median difference with its bootstrap range, and the null's verdicts."""
    from scipy.stats import wilcoxon

    rng = np.random.default_rng(seed)
    rows = []
    for (factor, vet), g in pl.groupby(["factor", "vetting"]):
        d = g["difference"].to_numpy()
        boot = np.median(d[rng.integers(0, len(d), (n_boot, len(d)))], axis=1)
        rows.append({
            "factor": factor, "vetting": vet, "places": len(d), "median_difference": float(np.median(d)),
            "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5)),
            "above_range": int((g["inside"] > g["random_hi"]).sum()), "below_range": int((g["inside"] < g["random_lo"]).sum()),
            "positive": int((d > 0).sum()), "wilcoxon_p": float(wilcoxon(d).pvalue) if len(d) >= 6 and np.any(d) else np.nan,
            "median_half_range": float(((g["random_hi"] - g["random_lo"]) / 2).median()),
        })
    return pd.DataFrame(rows)


def at_equal_brightness(pl: pd.DataFrame, vetting: str = "yes") -> pd.DataFrame:
    """Each parameter's difference where brain coral is as bright as the rest: the intercept of a line through places.

    Several band depths follow brightness in CRISM data whatever the mineral, and brain coral is slightly brighter.
    """
    from scipy.stats import linregress, spearmanr

    w = pl[pl["vetting"] == vetting].pivot(index="place", columns="factor", values="difference")
    rows = []
    for f in w.columns.drop("R770"):
        d = w[[f, "R770"]].dropna()
        d = d[(d[f] - d[f].median()).abs() < 10 * (d[f] - d[f].median()).abs().median() + 1e-12]  # wild places out
        fit = linregress(d["R770"], d[f])
        rows.append({"factor": f, "vetting": vetting, "places": len(d), "rho_with_brightness": float(spearmanr(d[f], d["R770"])[0]),
                     "at_equal_brightness": float(fit.intercept), "standard_error": float(fit.intercept_stderr)})
    return pd.DataFrame(rows)


def figure(summ: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    mc._style()
    order = ["yes", "maybe", "no"]
    fig, grid = plt.subplots(2, 3, figsize=(7.2, 3.9), sharey=True, constrained_layout=True)
    axes = grid.ravel()
    for ax, (p, title, k, unit) in zip(axes, PANELS, strict=True):
        g = summ[summ["factor"] == p].set_index("vetting")
        ax.axvline(0, color="#c2c2c2", lw=0.8)
        for i, v in enumerate(order):
            if v in g.index:
                r = g.loc[v]
                ax.plot([r["lo"] * k, r["hi"] * k], [i, i], color="#c2c2c2", lw=3, solid_capstyle="round")
                ax.plot(r["median_difference"] * k, i, "o", ms=5, color=mc.COLOR[v], mec="white", mew=0.7)
        ax.set_title(title, fontsize=7.2, loc="left", color=mc.INK)
        ax.set_xlabel(f"Inside − rest ({unit})", fontsize=6.5)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.tick_params(labelsize=6.2, length=0)
        ax.grid(axis="x", color=mc.GRID, lw=0.5)
    n = summ[summ["factor"] == "R770"].set_index("vetting")["places"]
    for ax in grid[:, 0]:
        ax.set_yticks(range(len(order)), [f"{mc.VETTING[v]} ({int(n.get(v, 0))})" for v in order], fontsize=6.8)
    axes[0].set_ylim(len(order) - 0.5, -0.5)
    fig.suptitle("CRISM multispectral survey (181 m): flagged ground against the rest of each image\n"
                 "Median over places with the 95% range of the median; number of places in brackets",
                 fontsize=8.5, x=0.01, ha="left")
    mc._save(fig, "fig_crism_survey", summ)
    plt.close(fig)


def write_overlays(table: pd.DataFrame, grids: dict[str, dict[str, np.ndarray]]) -> None:
    import overlays

    t = table[table["registered"]]
    images = {}
    for obs, g in t.groupby("name"):
        stats = {r["factor"]: {k: float(f"{r[k]:.5g}") for k in ("inside", "around", "difference", "random_lo", "random_hi")}
                 for r in g.to_dict("records") if r["factor"] in OVERLAYS}
        first = g.iloc[0]
        images[obs] = {
            "grids": grids[obs], "vetting": first["vetting"], "product": first["product"], "stats": stats,
            "caption": f"CRISM multispectral survey tile {first['product'].split('_')[0].upper()}, 181 m pixels: each "
                       f"128 m tile shows the survey pixel it lies in, moved {int(first['dline'])} lines and "
                       f"{int(first['dsample'])} samples to match HiRISE. Strips of different dates meet at seams. "
                       "White line: brain coral.",
        }
    overlays.write(SITE, {
        "generated_by": "story/make_crism_survey.py",
        "source": "MRO CRISM multispectral survey map tiles (MRO-M-CRISM-5-RDR-MULTISPECTRAL-V1.0, version 4), "
                  "summary parameters of Viviano-Beck et al. 2014",
        "grid": "the classifier's tile grid (site/public/data/masks/<image>.png), one overlay pixel per tile",
    }, {p: next((t for q, t, _, _ in PANELS if q == p), p) for p in OVERLAYS}, images)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=Path("/tmp/crism_survey"), help="folder for labels and the rows read")
    ap.add_argument("--only", nargs="*", help="image ids to run (default: every vetted image with a mask)")
    ap.add_argument("--workers", type=int, default=5, help="images downloaded at once (1 to 8)")
    a = ap.parse_args()
    if not 1 <= a.workers <= 8:
        raise SystemExit("--workers must be 1 to 8")
    table, log, grids = run(a.cache, a.only, a.workers)
    if a.only:
        print(table[["name", "factor", "inside", "around", "random_lo", "random_hi", "registered"]].round(5).to_string())
        return
    table.round(6).to_csv(OUT / "survey_inside_outside.csv", index=False)
    log.to_csv(OUT / "survey_log.csv", index=False)
    pl = mc.places(table[table["registered"]])
    summ = summary(pl)
    summ.round(6).to_csv(OUT / "survey_summary.csv", index=False)
    at_equal_brightness(pl).round(6).to_csv(OUT / "survey_equal_brightness.csv", index=False)
    figure(summ)
    write_overlays(table, grids)
    print(log["outcome"].value_counts().to_string())


if __name__ == "__main__":
    main()
