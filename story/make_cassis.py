"""CaSSIS colour images at brain coral sites: flagged ground against the rest of each HiRISE image.

Reads the calibrated stitched images (ESA PSA, one per filter) that /mnt/project-files/cassis/README.md lists,
places each on its HiRISE image (brainterrain.cassis: eight possible arrangements, the one that matches the HiRISE
browse image is kept), and compares tiles the classifier flags with the image's other tiles. The archive stretches
every image to 1-255 on its own, so the numbers are in units of the image's scatter, never percent, and colour is
the short filter's departure from a line in the long one.

    python3 story/make_cassis.py --data /mnt/project-files/cassis/ --cache /tmp/cassis

Writes story/data/cassis/{placements,sites}.csv, fig_cassis_sites.* and the map's overlays (site/public/data/cassis).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))
sys.path.insert(0, str(ROOT / "story"))

import make_crism as mc
from brainterrain import cassis, pds

OUT = ROOT / "story" / "data" / "cassis"
SITE = ROOT / "site" / "public" / "data" / "cassis"
VETTED = ROOT / "story" / "data" / "vetted_sites_thermal_inertia.csv"
BINS = (8, 4)  # the search is run at both (about 37 and 18 m a pixel) and must agree
REACH_KM = 5.0  # how far the label's corners may be off
SMOOTH_KM = 0.6  # brightness is compared after removing what is smoother than this
GUARD_KM = 0.5  # a rival peak counts when it is further than this from the best
MIN_R, MIN_MARGIN, AGREE_KM = 0.2, 0.05, 0.15
PAIR_R, PAIR_TILES, PAIR_SMOOTH = 0.8, 100, 6.0  # two filters placed on their own must then agree tile by tile
# Of the eight arrangements the label allows, every clear match in a search of all eight (r of 0.4 or more: eight
# images at five sites) has the first framelet at the lowest samples and the array unmirrored. Only those two are searched.
PHYSICAL = tuple(o for o in cassis.ORIENTATIONS if o.first == "lo" and o.line * o.sample == -1)
MIN_TILES = 30  # flagged and not flagged, each
N_NULL = 200
ORDER = ("BLU", "PAN", "RED", "NIR")


def products(folder: Path) -> list[Path]:
    """One file per observation and filter: the newer calibration (``__4_0``) where both versions are there."""
    import re

    best: dict[tuple[str, str], Path] = {}
    for p in sorted(folder.iterdir()):
        m = re.search(r"-(BLU|PAN|RED|NIR)-(\d+)-sti", p.name)
        if p.suffix != ".dat" or not m:
            continue
        key = (m.group(2), m.group(1))
        if key not in best or "__4_0" in p.name:
            best[key] = p
    return [best[k] for k in sorted(best)]


def search(img: np.ndarray, pixel_km: float, lab: cassis.Label, frame: cassis.Frame, thumb: np.ndarray) -> list[dict[str, Any]]:
    """Each physical arrangement's best match with the HiRISE browse image, best first."""
    u, v = cassis.framelet_axes(lab.corners)
    ref = frame.reference(thumb, pixel_km)
    found = cassis.search(
        img, pixel_km, [float(c) for c in frame.km(*lab.corners["UL"])], u / np.hypot(*u), v / np.hypot(*v), ref,
        reach=round(REACH_KM / pixel_km), smooth=SMOOTH_KM / pixel_km, guard=round(GUARD_KM / pixel_km),
        min_overlap=max(400, int(0.05 * np.isfinite(ref).sum())), orientations=PHYSICAL,
    )  # fmt: skip
    return [{"match": m, "orient": m.orient, "dy": m.dy, "dx": m.dx, "r": m.r, "elsewhere": m.elsewhere, "at_edge": m.at_edge,
             "pixel_km": m.pixel_km} for m in found]


def placement(path: Path, frame: cassis.Frame, thumb: np.ndarray) -> dict[str, Any]:
    """Where a stitched image may lie on its HiRISE image: the best place for each arrangement, and which are clear.

    An arrangement is clear on its own (``alone``) when the two resolutions put it in the same place (within
    AGREE_KM), not at the end of the search, and the finer one's correlation is MIN_R or more and MIN_MARGIN above
    everything else tried. ``site`` adds the other test: two filters placed separately that then agree.
    """
    lab = cassis.parse_label(path.with_suffix(".xml").read_text(errors="replace"))
    raw = np.memmap(path, dtype="<u2", mode="r", shape=(lab.lines, lab.samples))
    img = cassis.binned(raw, BINS[1])
    fine = search(img, lab.scale_m * BINS[1] / 1000.0, lab, frame, thumb)
    coarse = {f["orient"]: f for f in search(cassis.binned(raw, BINS[0]), lab.scale_m * BINS[0] / 1000.0, lab, frame, thumb)}
    for f in fine:
        c = coarse.get(f["orient"])
        f["rival"] = max([f["elsewhere"]] + [g["r"] for g in fine if g is not f])
        f["apart_km"] = float(np.hypot((f["dy"] * f["pixel_km"]) - c["dy"] * c["pixel_km"], f["dx"] * f["pixel_km"] - c["dx"] * c["pixel_km"])) if c else np.inf
        f["alone"] = bool(f is fine[0] and not f["at_edge"] and f["apart_km"] <= AGREE_KM and f["r"] >= MIN_R
                          and f["r"] - f["rival"] >= MIN_MARGIN)
    return {"label": lab, "file": path.name, "img": img, "fits": fine}


def compare(values: np.ndarray, brain: np.ndarray, valid: np.ndarray, rng: np.random.Generator) -> dict[str, float] | None:
    """Flagged against not flagged, with the same outline moved about the image as the null."""
    have = valid & np.isfinite(values)
    if min((have & brain).sum(), (have & ~brain).sum()) < MIN_TILES:
        return None
    z = cassis.standardised_difference(values, have & brain, have & ~brain)
    null = []
    for _ in range(N_NULL):
        moved = np.roll(brain, (int(rng.integers(1, brain.shape[0])), int(rng.integers(brain.shape[1]))), (0, 1))
        if min((have & moved).sum(), (have & ~moved).sum()) >= MIN_TILES:
            null.append(cassis.standardised_difference(values, have & moved, have & ~moved))
    lo, hi = (np.percentile(null, [2.5, 97.5]) if len(null) >= 50 else (np.nan, np.nan))
    return {"z": z, "null_lo": float(lo), "null_hi": float(hi), "flagged": int((have & brain).sum()),
            "others": int((have & ~brain).sum())}


def agreement(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    """Correlation of two filters over the tiles both cover, after removing what is smoother than PAIR_SMOOTH tiles."""
    both = np.isfinite(a) & np.isfinite(b)
    if both.sum() < PAIR_TILES:
        return np.nan, int(both.sum())
    ha, hb = cassis.highpass(np.where(both, a, np.nan), PAIR_SMOOTH), cassis.highpass(np.where(both, b, np.nan), PAIR_SMOOTH)
    ok = np.isfinite(ha) & np.isfinite(hb)
    if ok.sum() < PAIR_TILES or ha[ok].std() == 0 or hb[ok].std() == 0:
        return np.nan, int(ok.sum())
    return float(np.corrcoef(ha[ok], hb[ok])[0, 1]), int(ok.sum())


def choose(cands: dict[str, dict[str, Any]]) -> tuple[cassis.Orientation | None, dict[str, dict[str, Any]]]:
    """Of one observation's filters, the arrangement to trust and, per filter, how it was confirmed.

    ``cands[filter]`` holds ``fits`` (per arrangement, with ``tiles``). The clearest filter that passes alone
    settles the arrangement. Another filter is kept when it passes alone too, or when its own best place agrees
    tile by tile (PAIR_R) with a filter that does: the filters look alike, so agreement between two of them shows
    they lie on each other, not that either lies on HiRISE.
    """
    alone = sorted(((f["r"], f["orient"], k) for k, c in cands.items() for f in c["fits"] if f["alone"]), key=lambda t: -t[0])
    if not alone:
        return None, {}
    orient = alone[0][1]
    fits = {k: next((f for f in c["fits"] if f["orient"] == orient), None) for k, c in cands.items()}
    how: dict[str, dict[str, Any]] = {k: {"by": "alone"} for _, o, k in alone if o == orient}
    for k, f in fits.items():
        if k in how or f is None or f["at_edge"]:
            continue
        r, with_ = max((agreement(f["tiles"], fits[a]["tiles"])[0], a) for a in how if how[a]["by"] == "alone")
        if np.isfinite(r) and r >= PAIR_R:
            how[k] = {"by": "pair", "pair_r": r, "pair_with": with_}
    return orient, how


def site(obs: str, folder: Path, cache: Path, ex: Any, rng: np.random.Generator) -> dict[str, Any]:
    label = ex.cached(f"{ex.HIRISE}/RDR/{ex.hirise_dir(obs)}/{obs}_RED.LBL", cache / f"{obs}_RED.LBL")
    hg = pds.HiriseGeometry.from_label(label.decode("latin-1"))
    brain, valid, thumb = ex.repo_mask(obs, cache)
    frame = cassis.Frame.of(hg)
    by_uid: dict[str, dict[str, dict[str, Any]]] = {}
    for path in products(folder):
        p = placement(path, frame, thumb)
        for f in p["fits"]:
            f["tiles"] = cassis.tile_means(p["img"], f["match"], brain.shape, frame.tile_km(brain.shape))
        del p["img"]
        by_uid.setdefault(p["label"].uid, {})[p["label"].filter] = p
    places, rows, tiles = [], [], {}
    for uid, cands in sorted(by_uid.items()):
        orient, how = choose(cands)
        for filt in [f for f in ORDER if f in cands]:
            lab, fits = cands[filt]["label"], cands[filt]["fits"]
            f = next((g for g in fits if g["orient"] == orient), fits[0] if fits else None)
            row: dict[str, Any] = {"name": obs, "file": cands[filt]["file"], "uid": uid, "filter": filt, "time": lab.time,
                                   "incidence": lab.incidence, "scale_m": lab.scale_m, "placed": filt in how,
                                   "by": how.get(filt, {}).get("by", "")}
            if f is not None:
                row.update(line=f["orient"].line, sample=f["orient"].sample, r=f["r"], r_rival=f["rival"], apart_km=f["apart_km"],
                           at_edge=f["at_edge"], shift_south_km=f["dy"] * f["pixel_km"], shift_east_km=f["dx"] * f["pixel_km"],
                           pair_r=how.get(filt, {}).get("pair_r", np.nan), pair_with=how.get(filt, {}).get("pair_with", ""),
                           tiles=int(np.isfinite(f["tiles"]).sum()))
                if filt in how:
                    tiles[uid, filt] = f["tiles"]
            places.append(row)
            print(f"{obs} {uid} {filt}: " + (f"r {row['r']:.2f} against {row['r_rival']:.2f}, " if "r" in row else "no overlap, ")
                  + (f"placed ({row['by']})" if row["placed"] else "not placed"), flush=True)
        got = {f: tiles[uid, f] for f in ORDER if (uid, f) in tiles}
        for f, v in got.items():
            c = compare(v, brain, valid, rng)
            if c:
                rows.append({"name": obs, "uid": uid, "measure": f, "kind": "brightness", **c})
        if len(got) >= 2:
            short, long = next(iter(got)), list(got)[-1]
            res = cassis.colour_residual(got[short], got[long])
            c = compare(res, brain, valid, rng)
            if c:
                rows.append({"name": obs, "uid": uid, "measure": f"{short} beyond {long}", "kind": "colour", **c})
            tiles[uid, "COLOUR"] = res
    return {"places": places, "rows": rows, "tiles": tiles}


def run(data: Path, cache: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[tuple[str, str], np.ndarray]]]:
    cache.mkdir(parents=True, exist_ok=True)
    ex = mc.example()
    vet = dict(pd.read_csv(VETTED)[["name", "vetting"]].itertuples(index=False))
    places, rows, grids = [], [], {}
    for folder in sorted(p for p in data.iterdir() if p.is_dir()):
        obs = folder.name
        ex.check_obs(obs)
        if ex.mask_path(obs) is None:
            print(f"{obs}: no mask, skipped")
            continue
        rng = np.random.default_rng(int("".join(ch for ch in obs if ch.isdigit())) % 2**32)
        r = site(obs, folder, cache, ex, rng)
        places += [{**p, "vetting": vet.get(obs, "")} for p in r["places"]]
        rows += [{**p, "vetting": vet.get(obs, "")} for p in r["rows"]]
        grids[obs] = r["tiles"]
    return pd.DataFrame(places), pd.DataFrame(rows), grids


def summary(rows: pd.DataFrame, places: pd.DataFrame) -> pd.DataFrame:
    """Per vetting group and kind: images compared, their median, and how many fall outside their own null.

    An image counts once: the median over its filters (and observations). It is outside the null when any of its
    comparisons is, on the side its median lies.
    """
    out = []
    for (vetting, kind), g in rows.groupby(["vetting", "kind"]):
        per = g.groupby("name").agg(z=("z", "median"))
        g = g.assign(above=g["z"] > g["null_hi"], below=g["z"] < g["null_lo"])
        flags = g.groupby("name").agg(above=("above", "any"), below=("below", "any"), null=("null_lo", lambda v: v.notna().any()))
        out.append({
            "vetting": vetting, "kind": kind, "images": len(per), "median": float(per["z"].median()),
            "lowest": float(per["z"].min()), "highest": float(per["z"].max()), "positive": int((per["z"] > 0).sum()),
            "with_null": int(flags["null"].sum()), "above_null": int((flags["above"] & (per["z"] > 0)).sum()),
            "below_null": int((flags["below"] & (per["z"] < 0)).sum()),
            "images_placed": int(places[(places["vetting"] == vetting) & places["placed"]]["name"].nunique()),
            "images_tried": int(places[places["vetting"] == vetting]["name"].nunique()),
        })
    return pd.DataFrame(out)


def figure(rows: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    mc._style()
    rows = rows.assign(label=rows["name"] + rows.groupby("name")["uid"].transform(lambda u: np.where(u.nunique() > 1, " · " + u.str[-2:], "")))
    labels = list(dict.fromkeys(rows.sort_values(["vetting", "name", "uid"], ascending=[False, True, True])["label"]))
    y = {k: i for i, k in enumerate(labels[::-1])}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.9 + 0.3 * len(labels)), constrained_layout=True, sharey=True)
    mark = {"BLU": "o", "PAN": "s", "RED": "D", "NIR": "^"}
    for ax, kind, title in ((axes[0], "brightness", "Brightness, by filter"), (axes[1], "colour", "Colour: shortest filter beyond a line in the longest")):
        ax.axvline(0, color="#8a8a8a", lw=0.6)
        part = rows[rows["kind"] == kind]
        for k, r in enumerate(part.to_dict("records")):
            off = (list(mark).index(r["measure"]) - 1.5) * 0.17 if kind == "brightness" else 0.0
            yy = y[r["label"]] + off
            ax.plot([r["null_lo"], r["null_hi"]], [yy, yy], color="#bdbdbd", lw=2.4, solid_capstyle="round",
                    label="Same outline moved (95%)" if k == 0 else None)
            ax.plot(r["z"], yy, mark.get(r["measure"], "o"), ms=4.2, color=mc.COLOR.get(r["vetting"], mc.INK), mec="white", mew=0.6)
        ax.set_title(title, fontsize=7.5, loc="left", color=mc.INK)
        ax.set_xlabel("Flagged minus not flagged (image scatters)", fontsize=6.5)
        ax.tick_params(labelsize=6.5, length=0)
        ax.grid(axis="x", color=mc.GRID, lw=0.5)
    axes[0].set_yticks(list(y.values()), list(y.keys()), fontsize=6.5)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], marker=m, ls="", color=mc.INK, ms=4, label=f"{f} {cassis.WAVELENGTH_UM[f]:.2f} µm") for f, m in mark.items()]
    handles += [Line2D([], [], marker="o", ls="", color=mc.COLOR[g], ms=4, label=mc.VETTING[g]) for g in ("yes", "maybe", "no") if g in set(rows["vetting"]) and g in mc.COLOR]
    handles.append(Line2D([], [], color="#bdbdbd", lw=2.4, label="Same outline moved (95%)"))
    fig.legend(handles=handles, fontsize=6.5, frameon=False, loc="outside lower center", ncols=4)
    fig.suptitle("CaSSIS colour images: tiles the classifier flags against the image's other tiles\n"
                 "Units are the image's own scatter: the archive's images are stretched, so percent is not known",
                 fontsize=8.5, x=0.01, ha="left")
    mc._save(fig, "fig_cassis_sites", rows.drop(columns="label"))
    plt.close(fig)


def write_overlays(rows: pd.DataFrame, places: pd.DataFrame, grids: dict[str, dict[tuple[str, str], np.ndarray]]) -> None:
    """For each image the observation with most filters placed, each filter in units of its scatter about its median."""
    import overlays

    def unit(v: np.ndarray) -> np.ndarray:
        f = v[np.isfinite(v)]
        return (v - np.median(f)) / (1.4826 * np.median(np.abs(f - np.median(f))))

    images, labels = {}, {}
    names = {"BLU": "Blue filter, 0.50 µm", "PAN": "Panchromatic filter, 0.68 µm", "RED": "Red filter, 0.84 µm",
             "NIR": "Near-infrared filter, 0.94 µm", "COLOUR": "Colour: shortest filter beyond a line in the longest"}
    for obs, g in grids.items():
        uids = sorted({k[0] for k in g}, key=lambda u: -sum(k[0] == u for k in g))
        if not uids:
            continue
        uid = uids[0]
        mine = {k[1]: (v if k[1] == "COLOUR" else unit(v)) for k, v in g.items() if k[0] == uid and np.isfinite(v).sum() > 10}
        if not mine:
            continue
        p = places[(places["name"] == obs) & (places["uid"] == uid) & places["placed"]].iloc[0]
        found = rows[(rows["name"] == obs) & (rows["uid"] == uid)]
        said = "; ".join(f"{r['measure']} {r['z']:+.2f}" for r in found.to_dict("records"))
        images[obs] = {
            "grids": mine, "vetting": p["vetting"], "observation": uid,
            "caption": f"CaSSIS {p['time'][:10]}, about {p['scale_m']:.1f} m pixels averaged over each tile, sun "
                       f"{p['incidence']:.0f}° from overhead. The archive stretches each image, so values are in units "
                       "of the image's scatter about its median, not reflectance. "
                       + (f"Flagged against not flagged here: {said}. " if said else "Too few tiles on one side to compare. ")
                       + "White line: brain coral.",
        }
        labels.update({k: names[k] + (" (scatters; positive is bluer)" if k == "COLOUR" else " (image scatters from its median)") for k in mine})
    overlays.write(SITE, {
        "generated_by": "story/make_cassis.py",
        "source": "ExoMars Trace Gas Orbiter CaSSIS, calibrated stitched images (ESA Planetary Science Archive)",
        "grid": "the classifier's tile grid (site/public/data/masks/<image>.png), one overlay pixel per tile",
    }, {k: labels[k] for k in (*ORDER, "COLOUR") if k in labels}, images)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="folder with a subfolder of .dat and .xml files per HiRISE image")
    ap.add_argument("--cache", type=Path, default=Path("/tmp/cassis"), help="folder for HiRISE labels and browse images")
    a = ap.parse_args()
    if not a.data.is_dir():
        raise SystemExit(f"{a.data} is not a folder")
    places, rows, grids = run(a.data, a.cache)
    OUT.mkdir(parents=True, exist_ok=True)
    places.round(4).to_csv(OUT / "placements.csv", index=False)
    rows.round(4).to_csv(OUT / "sites.csv", index=False)
    if len(rows):
        summary(rows, places).round(4).to_csv(OUT / "summary.csv", index=False)
        figure(rows)
        write_overlays(rows, places, grids)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
