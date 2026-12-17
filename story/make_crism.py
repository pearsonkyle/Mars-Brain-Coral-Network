"""CRISM at every vetted image a targeted observation covers: the table, the site's overlays, the figures.

Runs the reduction of python/examples/07_crism_composition.py (its `load_scene` and `reduce`) over each image of
story/data/crism/coverage.csv that has a classifier mask in output/, and writes

  story/data/crism/inside_outside.csv       one row per image and parameter (inside, rest, moved-outline range)
  site/public/data/crism/index.json         per image: product, season, statistics, overlay files; value ranges
  site/public/data/crism/<image>_<param>.png  8-bit overlays on the tile grid split 4 x 4 (32 m), 255 = no data
  story/figures/fig_crism_summary.*         brain coral minus rest per place against the moved outline
  story/figures/fig_crism_dust.*            the same for brightness, colour and infrared slope (dust, grain size)
  story/figures/fig_crism_sites.*           maps of the confirmed images

coverage.csv comes from Mars-Liquid-Water-Climatology (scripts/terrain_crism.py coverage, PDS ODE). Bands are
fetched by HTTP range from pds-geosciences.wustl.edu and kept in --cache (about 100 MB an observation).

    python story/make_crism.py --cache /tmp/crism_cache [--no-figures]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from brainterrain import crism, pds

COVERAGE = ROOT / "story" / "data" / "crism" / "coverage.csv"
TABLE = ROOT / "story" / "data" / "crism" / "inside_outside.csv"
SITE = ROOT / "site" / "public" / "data" / "crism"
FIGS = ROOT / "story" / "figures"
SUB = 4
OVERLAYS = ["R770", "BD1900R2", "BD1500_2", "D2300", "BD2210_2", "SINDEX2", "OLINDEX3", "LCPINDEX2"]
# panels of a summary figure: parameter, title, factor on the values, unit of the axis
SUMMARY = [
    ("BD1900R2", "1.9 µm bound water\n(BD1900R2)", 100, "% of reflectance"),
    ("BD1900_2_if", "1.9 µm water, our own\nfrom the I/F cube", 100, "% of reflectance"),
    ("D2300", "Fe/Mg clays\n(D2300)", 100, "% of reflectance"),
    ("BD1500_2", "Water ice\n(BD1500_2)", 100, "% of reflectance"),
]
DUST = [
    ("R770", "Brightness\n(R770)", 100, "% reflectance"),
    ("RBR", "Red/blue ratio\n(RBR)", 1, "ratio"),
    ("BD530_2", "Ferric dust band\n(BD530_2)", 100, "% of reflectance"),
    ("ISLOPE1", "Infrared slope\n(ISLOPE1)", 1000, "× 0.001"),
]
VETTING = {"yes": "Confirmed brain coral", "maybe": "Maybe", "no": "Rejected (control)"}
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e7e7e7"
COLOR = {"yes": BLUE, "no": ORANGE, "maybe": AQUA}


def example() -> Any:
    spec = importlib.util.spec_from_file_location(
        "crism_example", ROOT / "python" / "examples" / "07_crism_composition.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- tables (tested)


def read_coverage(path: Path) -> pd.DataFrame:
    cov = pd.read_csv(path)
    need = {"image_id", "lat", "lon", "vetting", "product", "ls", "incidence", "share_of_hirise", "label_url"}
    if not need <= set(cov.columns):
        raise SystemExit(f"{path}: needs columns {sorted(need)}")
    if not cov["lat"].between(-90, 90).all():
        raise SystemExit(f"{path}: latitude out of range")
    if not cov["vetting"].isin(list(VETTING)).all():
        raise SystemExit(f"{path}: vetting must be one of {list(VETTING)}")
    if not cov["label_url"].str.startswith("https://pds-geosciences.wustl.edu/").all():
        raise SystemExit(f"{path}: label_url must point at pds-geosciences.wustl.edu")
    return cov


def best_products(cov: pd.DataFrame) -> pd.DataFrame:
    """One MTRDR per image: the one covering most of it."""
    return cov.sort_values("share_of_hirise", ascending=False).drop_duplicates("image_id").sort_values("image_id")


def places(table: pd.DataFrame, tol_deg: float = 0.05) -> pd.DataFrame:
    """Images of the same ground under the same CRISM observation (centres within ``tol_deg``) averaged into one."""
    t = table.copy()
    ids = (
        t[["name", "lat", "lon", "vetting", "product"]].drop_duplicates("name").sort_values("name").reset_index(drop=True)
    )
    place: list[int] = []
    for i, r in ids.iterrows():
        for j in range(i):
            q = ids.iloc[j]
            same = (q["vetting"], q["product"]) == (r["vetting"], r["product"])
            if same and abs(q["lat"] - r["lat"]) < tol_deg and abs(q["lon"] - r["lon"]) < tol_deg:
                place.append(place[j])
                break
        else:
            place.append(i)
    ids["place"] = place
    t = t.merge(ids[["name", "place"]], on="name")
    num = ["inside", "around", "random", "random_lo", "random_hi", "difference", "lat", "lon", "ls"]
    out = t.groupby(["place", "factor", "vetting", "product"], as_index=False).agg(
        {**{c: "mean" for c in num}, "name": lambda s: " + ".join(sorted(s))}
    )
    return out.sort_values(["vetting", "lat", "factor"], ascending=[False, False, True]).reset_index(drop=True)


def summary_table(pl: pd.DataFrame) -> pd.DataFrame:
    """Per parameter and vetting: places, median difference, how many fall outside the moved outline's range."""
    rows = []
    for (factor, vet), g in pl.groupby(["factor", "vetting"]):
        rows.append({
            "factor": factor, "vetting": vet, "places": len(g), "median_difference": g["difference"].median(),
            "above_range": int((g["inside"] > g["random_hi"]).sum()),
            "below_range": int((g["inside"] < g["random_lo"]).sum()),
            "median_half_range": ((g["random_hi"] - g["random_lo"]) / 2).median(),
        })
    return pd.DataFrame(rows)


def overlay_range(values: list[np.ndarray]) -> tuple[float, float]:
    """One display range per parameter for every image: the 1st to 99th percentile of all scenes, two digits."""
    v = np.concatenate([a[np.isfinite(a)].ravel() for a in values])
    if v.size == 0:
        raise ValueError("no finite values")
    lo, hi = np.percentile(v, [1, 99])
    step = 10.0 ** (np.floor(np.log10(max(hi - lo, 1e-12))) - 1)
    lo, hi = float(np.floor(lo / step) * step), float(np.ceil(hi / step) * step)
    return round(lo, 10), round(hi if hi > lo else lo + step, 10)


# ---------------------------------------------------------------- the run


def run(cache: Path, register: bool = True) -> tuple[pd.DataFrame, dict[str, dict]]:
    ex = example()
    scenes: dict[str, dict] = {}
    rows = []
    for c in best_products(read_coverage(COVERAGE)).to_dict("records"):
        obs = c["image_id"]
        ex.check_obs(obs)
        if not (ROOT / "output" / f"{obs}_RED" / f"{obs}_RED_classifier_mask.png").exists():
            print(f"{obs}: no mask, skipped")
            continue
        label = ex.cached(f"{ex.HIRISE}/RDR/{ex.hirise_dir(obs)}/{obs}_RED.LBL", cache / f"{obs}_RED.LBL")
        geo = pds.HiriseGeometry.from_label(label.decode("latin-1"))
        brain, valid, thumb = ex.repo_mask(obs, cache)
        lab, params = ex.load_scene(c["label_url"], cache, log=lambda *_: None)
        reg = ex.register_scene(geo, brain.shape, thumb, lab, params["R770"])
        if not register:
            reg["shift_px"] = (0.0, 0.0)
        tiles, use, stats = ex.reduce(geo, brain, valid, lab, params, reg["shift_px"])
        print(f"{obs} {c['vetting']} {c['product']}: {'measured' if stats else 'too few tiles'}", flush=True)
        if not stats:
            continue
        for s in stats:
            rows.append({"name": obs, "lat": c["lat"], "lon": c["lon"], "vetting": c["vetting"],
                         "product": c["product"], "ls": c["ls"], "incidence": c["incidence"],
                         "share_of_hirise": c["share_of_hirise"], "archive_check": lab["archive_check"],
                         "registered": bool(reg["used"] and register), "shift_east_m": reg["found_east_m"],
                         "shift_north_m": reg["found_north_m"], "reg_r": reg["r"], "reg_r_zero": reg["r_zero"],
                         "reg_r_elsewhere": reg["r_elsewhere"], **s})
        cg = crism.geometry(lab)
        scenes[obs] = {
            "cov": c, "brain": brain, "use": use, "thumb": thumb, "tiles": tiles, "stats": stats,
            "pixel_m": crism.pixel_size_m(lab),
            "reg": reg, "lab": lab, "geo": geo, "valid": valid,
            "grids": {p: crism.resample_to_grid(params[p], cg, geo, brain.shape, SUB, shift_px=reg["shift_px"])
                      for p in OVERLAYS},
        }
    return pd.DataFrame(rows), scenes


def write_overlays(scenes: dict[str, dict]) -> dict:
    from PIL import Image

    SITE.mkdir(parents=True, exist_ok=True)
    for old in SITE.glob("[EP]SP_*.png"):
        old.unlink()
    ranges = {p: overlay_range([s["grids"][p] for s in scenes.values()]) for p in OVERLAYS}
    index: dict[str, Any] = {
        "generated_by": "story/make_crism.py",
        "source": "MRO CRISM MTRDR (PDS Geosciences Node, MROCR_4001), refined summary parameters (SR); "
                  "Viviano-Beck et al. 2014",
        "grid": f"the classifier's tile grid (site/public/data/masks/<image>.png) with each tile split {SUB} x {SUB}: "
                f"overlay pixel (i, j) covers mask tile (i // {SUB}, j // {SUB})",
        "sub": SUB,
        "encoding": "8-bit grey PNG: value = lo + byte / 254 * (hi - lo) for bytes 0-254 (clipped); 255 = no CRISM data",
        "note": "CRISM sees the top millimetre. Band depths are fractions; values near zero or below mean no band.",
        "params": {p: {"label": crism.PARAMETERS[p], "lo": ranges[p][0], "hi": ranges[p][1]} for p in OVERLAYS},
        "images": {},
    }
    for obs, s in scenes.items():
        files = {}
        for p in OVERLAYS:
            b = crism.to_bytes(s["grids"][p], *ranges[p])
            files[p] = f"{obs}_{p}.png"
            Image.fromarray(b, mode="L").save(SITE / files[p])
        c = s["cov"]
        index["images"][obs] = {
            "vetting": c["vetting"], "product": c["product"][:11].upper(), "product_id": c["product"],
            "label_url": c["label_url"], "ls": round(float(c["ls"]), 1), "incidence": round(float(c["incidence"]), 1),
            "pixel_m": round(s["pixel_m"]), "share_of_image": float(c["share_of_hirise"]),
            "shape": list(s["grids"][OVERLAYS[0]].shape), "files": files,
            "stats": {r["factor"]: {k: float(f"{r[k]:.5g}") for k in ("inside", "around", "difference", "random_lo",
                                                                    "random_hi")} | {
                "brain_tiles": r["brain_tiles"], "other_tiles": r["other_tiles"]} for r in s["stats"]},
        }
    (SITE / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    return index


# ---------------------------------------------------------------- figures


def _style() -> None:
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
        "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False, "xtick.color": INK2,
        "ytick.color": INK, "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def _save(fig: Any, name: str, table: pd.DataFrame) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.png", dpi=300)
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(SITE / f"{name}.png", dpi=200)  # the copy Analyze, Process the data shows
    table.to_csv(FIGS / f"{name}.csv", index=False, float_format="%.6g")


def figure_summary(pl: pd.DataFrame, panels: list[tuple[str, str, float, str]], name: str, title: str) -> None:
    """Per place: brain coral minus the moved outline's median, with the outline's 95% range as a bar."""
    import matplotlib.pyplot as plt

    _style()
    order = pl[pl["factor"] == panels[0][0]].copy()
    order["rank"] = order["vetting"].map({"yes": 0, "maybe": 1, "no": 2})
    order = order.sort_values(["rank", "lat"], ascending=[True, False]).reset_index(drop=True)
    labels = [f"{r['name'].split(' + ')[0]}{' (+1)' if ' + ' in r['name'] else ''}" for _, r in order.iterrows()]
    y = {p: i for i, p in enumerate(order["place"])}
    fig, axes = plt.subplots(1, len(panels), figsize=(7.2, 0.24 * len(order) + 1.5), sharey=True,
                             constrained_layout=True)
    out = []
    for ax, (factor, head, k, unit) in zip(axes, panels, strict=True):
        g = pl[pl["factor"] == factor]
        ax.axvline(0, color="#c2c2c2", lw=0.8, zorder=1)
        for _, r in g.iterrows():
            yy = y[r["place"]]
            lo, hi, d = (r["random_lo"] - r["random"]) * k, (r["random_hi"] - r["random"]) * k, (
                r["inside"] - r["random"]) * k
            ax.plot([lo, hi], [yy, yy], color="#c2c2c2", lw=4, solid_capstyle="round", zorder=2)
            ax.plot(d, yy, "o", ms=5.5, color=COLOR[r["vetting"]], mec="white", mew=0.8, zorder=3)
            out.append({"factor": factor, "images": r["name"], "vetting": r["vetting"], "product": r["product"],
                        "inside_minus_moved_median": d / k, "moved_lo": lo / k, "moved_hi": hi / k})
        ax.set_title(head, fontsize=8, color=INK, loc="left")
        ax.set_xlabel(f"Difference ({unit})", fontsize=7)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(order)), labels, fontsize=7)
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], marker="o", ls="", ms=5.5, color=COLOR[v], label=VETTING[v])
               for v in ("yes", "maybe", "no") if (order["vetting"] == v).any()]
    handles.append(plt.Line2D([], [], color="#c2c2c2", lw=4, label="Same outline moved elsewhere in the image (95%)"))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), fontsize=7)
    fig.suptitle(f"{title}\nBrain coral tiles minus the median of the same outline moved elsewhere in the image",
                 fontsize=9, x=0.01, ha="left")
    _save(fig, name, pd.DataFrame(out))
    plt.close(fig)


def figure_sites(scenes: dict[str, dict], index: dict) -> None:
    """Each confirmed image: HiRISE with the brain coral outline, then two CRISM parameters under the same outline."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    _style()
    seq = LinearSegmentedColormap.from_list("seq", ["#eef5fe", "#84b9f3", "#257de0", "#0e3d7e"])
    seq.set_bad("#f3f3f3")
    show = ["R770", "BD1900R2"]
    obs = [o for o, s in scenes.items() if s["cov"]["vetting"] == "yes"]
    obs.sort(key=lambda o: -float(scenes[o]["cov"]["lat"]))
    ncol = 5
    nrow = int(np.ceil(len(obs) / ncol))
    panel_w = 7.2 / (ncol * 3)
    aspect = [scenes[o]["brain"].shape[0] / scenes[o]["brain"].shape[1] for o in obs]
    heights = [panel_w * max(aspect[r * ncol:(r + 1) * ncol]) + 0.2 for r in range(nrow)]
    fig = plt.figure(figsize=(7.2, sum(heights) + 1.15))
    outer = fig.add_gridspec(nrow, ncol, left=0.01, right=0.99, top=1 - 0.6 / fig.get_figheight(),
                             bottom=0.6 / fig.get_figheight(), wspace=0.08, hspace=0.0, height_ratios=heights)
    rows = []
    for k, o in enumerate(obs):
        s = scenes[o]
        inner = outer[k // ncol, k % ncol].subgridspec(1, 3, wspace=0.04)
        axes = [fig.add_subplot(inner[0, i]) for i in range(3)]
        brain = s["brain"]
        ext = (0, brain.shape[1], brain.shape[0], 0)
        xs, ys = np.arange(brain.shape[1]) + 0.5, np.arange(brain.shape[0]) + 0.5
        axes[0].imshow(s["thumb"], cmap="gray", extent=ext)
        for ax, p in zip(axes[1:], show, strict=True):
            g = s["grids"][p]
            lo, hi = np.nanpercentile(g, [2, 98])
            ax.imshow(np.ma.masked_invalid(g), cmap=seq, vmin=lo, vmax=hi, extent=ext, interpolation="nearest")
        for ax in axes:
            ax.contour(xs, ys, brain.astype(float), levels=[0.5], colors=ORANGE, linewidths=0.4)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_anchor("N")
            for sp in ax.spines.values():
                sp.set_visible(False)
        im = index["images"][o]
        st = im["stats"].get("BD1900R2", {})
        axes[1].set_title(f"{o}\n{im['product']}, Ls {im['ls']:.0f}°, {st.get('difference', float('nan')) * 100:+.2f}%",
                          fontsize=6, color=INK)
        rows.append({"image": o, "product": im["product_id"], "lat": s["cov"]["lat"], "lon": s["cov"]["lon"],
                     "ls": s["cov"]["ls"], "bd1900r2_inside": st.get("inside"), "bd1900r2_rest": st.get("around"),
                     "bd1900r2_difference": st.get("difference")})
    fig.text(0.01, 0.12 / fig.get_figheight(),
             "Each image, left to right: HiRISE; CRISM brightness (R770); CRISM 1.9 µm bound water (BD1900R2).\n"
             "Orange: the classifier's brain coral outline. CRISM panels run light to dark blue over that panel's own "
             "2nd-98th percentile;\ngrey is no CRISM data. The % is BD1900R2 on brain coral minus the rest of the image.",
             fontsize=6.5, color=INK2, va="bottom")
    fig.suptitle("Confirmed brain coral images under CRISM: the outline does not show in the water band",
                 fontsize=9, x=0.01, ha="left")
    _save(fig, "fig_crism_sites", pd.DataFrame(rows))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--no-register", action="store_true", help="leave each scene where its label puts it")
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    table, scenes = run(a.cache, not a.no_register)
    if table.empty:
        raise SystemExit("nothing measured")
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE, index=False, float_format="%.6g")
    index = write_overlays(scenes)
    pl = places(table)
    print(summary_table(pl[pl["factor"].isin([p[0] for p in SUMMARY + DUST])]).to_string(index=False))
    print(f"our 1930 nm band depth against the archive's BD1900_2: largest difference {table['archive_check'].max():.1e}")
    if not a.no_figures:
        figure_summary(pl, SUMMARY, "fig_crism_summary",
                       "CRISM at brain coral sites: no mineral or ice band separates brain coral from its surroundings")
        figure_summary(pl, DUST, "fig_crism_dust", "CRISM at brain coral sites: brightness, colour and slope")
        figure_sites(scenes, index)
    print(f"wrote {TABLE}, {len(index['images'])} images of overlays in {SITE}")


if __name__ == "__main__":
    main()
