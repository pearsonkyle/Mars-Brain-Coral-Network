"""Tianwen-1 MMS (visible, 23 bands) at brain coral images: brain coral against the rest, and against the strip.

Reads the Level 2B files in a folder of orbits (China's Lunar and Planetary Data Release System; downloaded by
hand, see the README beside them), finds every vetted image with a classifier mask that a strip crosses and, per
image and strip:

1. maps every classifier tile to a strip pixel (a plane through the GEO grid points near the image),
2. moves the strip by the whole-pixel shift that best matches HiRISE brightness,
3. fits each band against the share of brain coral in the pixel (brightness, and colour with shading removed),
   with the same outline moved elsewhere in the image as the null,
4. compares the image's mean colour with blocks of the same size along the same samples of the strip.

Then the images well inside a strip are summarised by vetting group (make "summary" and the figure).
Writes story/data/mms/sites.csv, bands.csv, summary.csv and fig_mms_sites.png. Bands are counted by index: the archive does
not serve the table of their wavelengths (0.378 to 1.076 µm over 23 bands). That band 1 is the blue end is read
off the radiance spectrum (lowest at band 1, peak near band 8, as sunlight off Mars), not off a document.

    python story/make_mms.py --data /path/to/tianwen1_mms --cache /tmp/mms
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
from brainterrain import mms, pds

OUT = ROOT / "story" / "data" / "mms"
SITE = ROOT / "site" / "public" / "data" / "mms"
VETTED = ROOT / "story" / "data" / "vetted_sites_thermal_inertia.csv"
NEAR_KM = 3.0  # an image is tried on a strip when a GEO grid point lies this close to its centre
MAX_SHIFT = (15, 4)  # lines and samples: about 3 km each way
MIN_PIXELS = 60  # and interpreted only with this many strip pixels
REF_BAND = 9  # a band in the middle of the range, for registration
N_NULL = 200
MIN_SAMPLES = 6  # fewer samples across the image than this: reported, not interpreted
# An image the GEO file puts partly off the strip is reported but not interpreted: the shift that brings it onto
# the strip is then chosen among shifts that also change how much of it is covered.


def _file(folder: Path, kind: str, ext: str) -> Path:
    found = [p for p in folder.iterdir() if f"_{kind}_" in p.name and p.name.endswith(ext)]
    if len(found) != 1:
        raise SystemExit(f"{folder}: expected one {kind} file ending {ext}, found {len(found)}")
    return found[0]


def load_orbit(folder: Path, cache: Path) -> dict[str, Any]:
    """GEO table, the line of each cube row, and the cube as a memory map."""
    sci = _file(folder, "SCI", ".2B")
    n = mms.cube_lines(sci.stat().st_size)
    g = cache / f"{folder.name}_geo.npz"
    if not g.exists():
        np.savez(g, **mms.parse_geo(_file(folder, "GEO", ".2B").read_text()))
    with np.load(g) as z:
        geo = {k: z[k] for k in z.files}
    lines, modes = mms.aux_lines(_file(folder, "AUX", ".2B").read_text())
    if len(lines) != n:
        raise SystemExit(f"{folder.name}: {n} cube rows but {len(lines)} AUX rows")
    return {"geo": geo, "lines": lines, "modes": modes,
            "cube": np.memmap(sci, dtype="<f4", mode="r", shape=(n, mms.BANDS, mms.SAMPLES))}


def site(obs: str, orbit: dict[str, Any], cache: Path, ex: Any, rng: np.random.Generator) -> dict[str, Any]:
    from PIL import Image

    label = ex.cached(f"{ex.HIRISE}/RDR/{ex.hirise_dir(obs)}/{obs}_RED.LBL", cache / f"{obs}_RED.LBL")
    hg = pds.HiriseGeometry.from_label(label.decode("latin-1"))
    brain, valid, thumb = ex.repo_mask(obs, cache)
    shape = brain.shape
    tile = round(hg.lines / shape[0])
    geo = orbit["geo"]
    la0, lo0 = hg.pixel_to_latlon(hg.lines / 2, hg.samples / 2)
    near = (np.abs(geo["lat"] - la0) < 0.6) & (np.abs((geo["lon"] - lo0 + 180) % 360 - 180) < 1.2)
    hl, hs = hg.latlon_to_pixel(geo["lat"][near], geo["lon"][near] % 360)
    fit = mms.fit_affine(hl, hs, geo["line"][near], geo["sample"][near])
    ty, tx = np.mgrid[0:shape[0], 0:shape[1]]
    ml, ms = fit.apply((ty.ravel() + 0.5) * tile, (tx.ravel() + 0.5) * tile)
    ml, ms = np.rint(ml).astype(int), np.rint(ms).astype(int)

    # the strip around the image, rows placed at their line numbers
    lo, hi = int(ml.min()) - 60, int(ml.max()) + 60
    keep = (orbit["lines"] >= lo) & (orbit["lines"] <= hi)
    block, first = mms.by_line(np.asarray(orbit["cube"][keep], float), orbit["lines"][keep])

    # registration against HiRISE brightness, tile by tile
    bright = np.asarray(Image.fromarray(thumb).convert("L").resize((shape[1], shape[0]), Image.BOX), float).ravel()
    v = valid.ravel()
    ones = np.ones(v.size, bool)
    px = mms.pixel_shares(ml, ms, ones, v, first, len(block))
    ref = mms.pixel_shares(ml, ms, ones, v, first, len(block))  # same pixels; mean brightness below
    key = ml.astype(np.int64) * 10_000 + ms
    order = {k: i for i, k in enumerate(px["line"] * 10_000 + px["sample"])}
    idx = np.array([order.get(k, -1) for k in key])
    ok = v & (idx >= 0)
    mean_bright = np.bincount(idx[ok], bright[ok], minlength=len(px["line"])) / np.maximum(px["tiles"], 1)
    full = px["tiles"] >= 0.5 * np.median(px["tiles"])
    reg = mms.best_shift(ref["line"][full], ref["sample"][full], mean_bright[full], block[:, REF_BAND, :], first)
    # A match is taken when it is clear and within MAX_SHIFT_KM of where the GEO file puts the image: a peak
    # further off, or at the end of the search, is another piece of ground that happens to look alike.
    near_label = abs(reg["dline"]) <= MAX_SHIFT[0] and abs(reg["dsample"]) <= MAX_SHIFT[1]
    used = reg["r"] >= 0.3 and reg["r"] >= reg["r_elsewhere"] + 0.05 and near_label
    dl, ds = (reg["dline"], reg["dsample"]) if used else (0, 0)

    def spectra_for(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = mms.pixel_shares(ml + dl, ms + ds, mask.ravel(), v, first, len(block))
        sp = block[p["line"] - first, :, p["sample"] - 1]
        good = (p["tiles"] >= 0.5 * np.median(p["tiles"])) & np.isfinite(sp).all(axis=1) & (sp > 0).all(axis=1)
        return p["share"][good], sp[good], p["sample"][good]

    share, sp, samples = spectra_for(brain)
    got = mms.share_slope(share, sp)
    null_b, null_c = [], []
    for _ in range(N_NULL):
        moved = np.roll(brain, (int(rng.integers(shape[0] // 6, shape[0] - shape[0] // 6)), int(rng.integers(shape[1]))), (0, 1))
        s2, sp2, _ = spectra_for(moved)
        if np.ptp(s2) > 0:
            o = mms.share_slope(s2, sp2)
            null_b.append(o["brightness"])
            null_c.append(o["colour"])
    nb, nc = np.array(null_b), np.array(null_c)

    # the image against blocks of the same size along the same samples (its neighbours along the track)
    cols = np.unique(samples) - 1
    n_img = int(ml.max() - ml.min()) + 1
    mid = (int(ml.min()) + int(ml.max())) // 2 + dl
    def colour(l0: int) -> np.ndarray:
        keep_l = (orbit["lines"] >= l0) & (orbit["lines"] < l0 + n_img)
        a = np.asarray(orbit["cube"][keep_l][:, :, cols], float)
        m = np.nanmedian(a, axis=(0, 2))
        return m / m.mean()
    here = colour(mid - n_img // 2)
    starts = [mid - n_img // 2 + k * n_img for k in range(-15, 16) if k not in (-1, 0, 1)]
    around = np.array([colour(s) for s in starts if s > orbit["lines"].min() and s + n_img < orbit["lines"].max()])
    rel = here / np.median(around, axis=0) - 1
    spread = np.percentile(around / np.median(around, axis=0) - 1, [2.5, 97.5], axis=0)

    n_samples = int(np.unique(samples).size)
    row = {
        "name": obs, "incidence": float(np.median(geo["incidence"][near])),
        "tile_m": tile * hg.label["MAP_SCALE"], "pixels": len(share), "samples_across": n_samples,
        "at_edge": bool(ms.min() < 1 or ms.max() > mms.SAMPLES),  # by the GEO file, part of the image is off the strip
        "interpreted": bool(n_samples >= MIN_SAMPLES and used and len(share) >= MIN_PIXELS
                            and not (ms.min() < 1 or ms.max() > mms.SAMPLES)),
        "brain_share": float(brain[valid].mean()),
        "fit_rms_line": fit.rms_line, "fit_rms_sample": fit.rms_sample,
        "registered": used, "dline": dl, "dsample": ds, "reg_r": reg["r"], "reg_r_zero": reg["r_zero"],
        "reg_r_elsewhere": reg["r_elsewhere"],
        "brightness": got["brightness"], "brightness_lo": float(np.percentile(nb, 2.5)),
        "brightness_hi": float(np.percentile(nb, 97.5)),
    }
    bands = pd.DataFrame({
        "name": obs, "band": np.arange(1, mms.BANDS + 1), "colour": got["colour"],
        "null_lo": np.percentile(nc, 2.5, axis=0), "null_hi": np.percentile(nc, 97.5, axis=0),
        "image_vs_strip": rel, "strip_lo": spread[0], "strip_hi": spread[1], "blocks": len(around),
    })
    row["bands_outside_null"] = int(((bands["colour"] < bands["null_lo"]) | (bands["colour"] > bands["null_hi"])).sum())
    row["bands_outside_strip"] = int(((rel < spread[0]) | (rel > spread[1])).sum())
    # each classifier tile's own strip pixel, relative to the image's median, for the map's image panel
    r, c = ml + dl - first, ms + ds - 1
    on = v & (r >= 0) & (r < len(block)) & (c >= 0) & (c < mms.SAMPLES)
    spx = np.full((v.size, mms.BANDS), np.nan)
    spx[on] = block[r[on], :, c[on]]
    mean = spx.mean(axis=1)
    blue = spx[:, :4].mean(axis=1) / mean
    grids = {"BRIGHT": (mean / np.nanmedian(mean)).reshape(shape), "BLUE": (blue / np.nanmedian(blue)).reshape(shape)}
    return {"row": row, "bands": bands, "grids": grids}


def crossings(geo: dict[str, np.ndarray], sites: pd.DataFrame) -> list[str]:
    """Vetted images whose centre has a GEO grid point within NEAR_KM (the strip passes over them)."""
    out = []
    lat, lon = np.radians(geo["lat"]), np.radians(geo["lon"])
    for s in sites.itertuples():
        band = np.abs(geo["lat"] - s.lat) < 0.1
        if not band.any():
            continue
        dlon = (lon[band] - np.radians(s.lon) + np.pi) % (2 * np.pi) - np.pi
        d = 3389.5 * np.hypot(lat[band] - np.radians(s.lat), dlon * np.cos(np.radians(s.lat)))
        if d.min() < NEAR_KM:
            out.append(s.name)
    return out


def vetted_with_masks() -> pd.DataFrame:
    t = pd.read_csv(VETTED)
    if not {"name", "lat", "lon", "vetting"} <= set(t.columns):
        raise SystemExit(f"{VETTED.name}: needs name, lat, lon, vetting")
    has = [(ROOT / "output" / f"{n}_RED" / f"{n}_RED_classifier_mask.png").exists() for n in t["name"]]
    return t[has][["name", "lat", "lon", "vetting"]]


def run(data: Path, cache: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str], dict[str, np.ndarray]]]:
    cache.mkdir(parents=True, exist_ok=True)
    ex = mc.example()
    rng = np.random.default_rng(0)
    sites = vetted_with_masks()
    vet = dict(zip(sites["name"], sites["vetting"], strict=True))
    rows, bands, grids = [], [], {}
    for folder in sorted(p for p in data.iterdir() if p.is_dir()):
        orbit = load_orbit(folder, cache)
        for obs in crossings(orbit["geo"], sites):
            ex.check_obs(obs)
            try:
                r = site(obs, orbit, cache, ex, rng)
            except (ValueError, IndexError) as e:  # too few pixels on the strip to fit anything
                print(f"{folder.name} {obs}: skipped ({e})")
                continue
            r["row"].update(orbit=folder.name, vetting=vet[obs], work_modes=" ".join(sorted(orbit["modes"])))
            r["bands"].insert(1, "orbit", folder.name)
            rows.append(r["row"])
            bands.append(r["bands"])
            grids[obs, folder.name] = r["grids"]
            print(f"{folder.name} {obs} ({vet[obs]}): {r['row']['pixels']} pixels, shift {r['row']['dline']} lines "
                  f"{r['row']['dsample']} samples (r {r['row']['reg_r']:.2f}), brightness "
                  f"{100 * r['row']['brightness']:+.1f}%, {'interpreted' if r['row']['interpreted'] else 'not interpreted'}",
                  flush=True)
    return pd.DataFrame(rows), pd.concat(bands, ignore_index=True), grids


def summary(sites: pd.DataFrame, bands: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per vetting group, over images (strips of one image averaged first): median brightness and colour per band.

    Band 0 is brightness. The range is the 95% bootstrap range of the median over images.
    """
    rng = np.random.default_rng(seed)
    use = sites[sites["interpreted"]]
    key = use[["name", "orbit"]].merge(bands, on=["name", "orbit"])
    wide = key.groupby(["name", "band"])["colour"].mean().unstack("band")
    wide.insert(0, 0, use.groupby("name")["brightness"].mean())
    vet = use.groupby("name")["vetting"].first()
    rows = []
    for g in ("yes", "maybe", "no"):
        a = wide[vet.reindex(wide.index) == g].to_numpy()
        if len(a) < 3:
            continue
        boot = np.median(a[rng.integers(0, len(a), (n_boot, len(a)))], axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        for k, b in enumerate(wide.columns):
            rows.append({"vetting": g, "band": int(b), "images": len(a), "median": float(np.median(a[:, k])),
                         "lo": float(lo[k]), "hi": float(hi[k]), "positive": int((a[:, k] > 0).sum())})
    return pd.DataFrame(rows)


def figure(sites: pd.DataFrame, summ: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    mc._style()
    groups = [g for g in ("yes", "no") if g in set(summ["vetting"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.5]})
    use = sites[sites["interpreted"]].groupby("name").agg(brightness=("brightness", "mean"), vetting=("vetting", "first"))
    ax = axes[0]
    ax.axhline(0, color="#8a8a8a", lw=0.6)
    rng = np.random.default_rng(1)
    for i, g in enumerate(groups):
        v = 100 * use[use["vetting"] == g]["brightness"].to_numpy()
        ax.plot(i + rng.uniform(-0.16, 0.16, len(v)), v, "o", ms=3.2, color=mc.COLOR[g], mec="white", mew=0.5, alpha=0.9)
        r = summ[(summ["vetting"] == g) & (summ["band"] == 0)].iloc[0]
        ax.plot([i - 0.3, i + 0.3], [100 * r["median"]] * 2, color=mc.INK, lw=1.2)
        ax.text(i, ax.get_ylim()[1], "", fontsize=6)
    ax.set_xticks(range(len(groups)), [f"{mc.VETTING[g]}\n({int(summ[summ['vetting'] == g]['images'].iloc[0])} images)"
                                       for g in groups], fontsize=6.5)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel("Brightness, flagged against not (%)", fontsize=6.5)
    ax.set_title("Brightness (line: median)", fontsize=7.5, loc="left", color=mc.INK)
    ax = axes[1]
    ax.axhline(0, color="#8a8a8a", lw=0.6)
    for g in groups:
        b = summ[(summ["vetting"] == g) & (summ["band"] > 0)]
        ax.fill_between(b["band"], 100 * b["lo"], 100 * b["hi"], color=mc.COLOR[g], alpha=0.18, lw=0)
        ax.plot(b["band"], 100 * b["median"], color=mc.COLOR[g], lw=1.5, label=mc.VETTING[g])
    ax.set_xlabel("Band (blue to near-infrared)", fontsize=6.5)
    ax.set_ylabel("Colour, flagged against not (%)", fontsize=6.5)
    ax.set_title("Colour with shading removed (median, 95% range)", fontsize=7.5, loc="left", color=mc.INK)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    for ax in axes:
        ax.tick_params(labelsize=6.5, length=0)
        ax.grid(axis="y", color=mc.GRID, lw=0.5)
    fig.suptitle("Tianwen-1 MMS, visible bands: ground the classifier flags against the rest of each image\n"
                 "A line through the strip pixels of each image: pure flagged ground against none",
                 fontsize=8.5, x=0.01, ha="left")
    mc._save(fig, "fig_mms_sites", summ)
    plt.close(fig)


def write_overlays(sites: pd.DataFrame, grids: dict[tuple[str, str], dict[str, np.ndarray]]) -> None:
    """For each image its best-matched interpreted strip, on the tile grid."""
    import overlays

    use = sites[sites["interpreted"]].sort_values("reg_r", ascending=False).drop_duplicates("name")
    images = {}
    for r in use.to_dict("records"):
        images[r["name"]] = {
            "grids": grids[r["name"], r["orbit"]], "vetting": r["vetting"], "orbit": r["orbit"],
            "caption": f"Tianwen-1 MMS orbit {r['orbit']}, visible bands only, about 0.7 km pixels (each holds some "
                       f"thirty tiles), sun {r['incidence']:.0f}° from overhead. Values are relative to the image's "
                       f"median. Over this image a pixel of pure flagged ground reads {100 * r['brightness']:+.1f}% in "
                       "brightness against one with none. White line: brain coral.",
        }
    overlays.write(SITE, {
        "generated_by": "story/make_mms.py",
        "source": "Tianwen-1 Mars Mineralogical Spectrometer, Level 2B, visible detector (NAOC Lunar and Planetary "
                  "Data Release System)",
        "grid": "the classifier's tile grid (site/public/data/masks/<image>.png), one overlay pixel per tile",
    }, {"BRIGHT": "Brightness, mean of 23 visible bands (1 = image median)",
        "BLUE": "Blue share: four bluest bands over all (1 = image median)"}, images)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="folder with a subfolder of Level 2B files per orbit")
    ap.add_argument("--cache", type=Path, default=Path("/tmp/mms"), help="folder for labels, thumbnails and GEO arrays")
    a = ap.parse_args()
    if not a.data.is_dir():
        raise SystemExit(f"{a.data} is not a folder")
    sites, bands, grids = run(a.data, a.cache)
    OUT.mkdir(parents=True, exist_ok=True)
    sites.round(5).to_csv(OUT / "sites.csv", index=False)
    bands.round(6).to_csv(OUT / "bands.csv", index=False)
    summ = summary(sites, bands)
    summ.round(6).to_csv(OUT / "summary.csv", index=False)
    figure(sites, summ)
    write_overlays(sites.assign(orbit=sites["orbit"].astype(str)), grids)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
