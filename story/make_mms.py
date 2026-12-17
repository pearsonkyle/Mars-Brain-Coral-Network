"""Tianwen-1 MMS (visible, 23 bands) at brain coral images: brain coral against the rest, and against the strip.

Reads the Level 2B files of four orbits (China's Lunar and Planetary Data Release System; downloaded by hand,
see the README beside them) and, per HiRISE image a strip crosses:

1. maps every classifier tile to a strip pixel (a plane through the GEO grid points near the image),
2. moves the strip by the whole-pixel shift that best matches HiRISE brightness,
3. fits each band against the share of brain coral in the pixel (brightness, and colour with shading removed),
   with the same outline moved elsewhere in the image as the null,
4. compares the image's mean colour with blocks of the same size along the same samples of the strip.

Writes story/data/mms/sites.csv, bands.csv and fig_mms_sites.png. Bands are counted by index: the archive does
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
# orbit: the vetted (confirmed) images its strip crosses
SITES = {"01073": ["ESP_040351_2210", "ESP_055027_2250"], "00950": ["ESP_050473_2200"], "05210": ["ESP_046180_2225"]}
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
    used = reg["r"] >= 0.3 and reg["r"] >= reg["r_elsewhere"] + 0.05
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
        "name": obs, "orbit": None, "incidence": float(np.median(geo["incidence"][near])),
        "tile_m": tile * hg.label["MAP_SCALE"], "pixels": len(share), "samples_across": n_samples,
        "at_edge": bool(ms.min() < 1 or ms.max() > mms.SAMPLES),  # by the GEO file, part of the image is off the strip
        "interpreted": n_samples >= MIN_SAMPLES and used and not (ms.min() < 1 or ms.max() > mms.SAMPLES),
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
    return {"row": row, "bands": bands}


def run(data: Path, cache: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    cache.mkdir(parents=True, exist_ok=True)
    ex = mc.example()
    rng = np.random.default_rng(0)
    rows, bands = [], []
    for orb, images in SITES.items():
        orbit = load_orbit(data / orb, cache)
        for obs in images:
            ex.check_obs(obs)
            r = site(obs, orbit, cache, ex, rng)
            r["row"]["orbit"] = orb
            r["row"]["work_modes"] = " ".join(sorted(orbit["modes"]))
            rows.append(r["row"])
            bands.append(r["bands"])
            print(f"{obs}: {r['row']['pixels']} pixels, shift {r['row']['dline']} lines {r['row']['dsample']} samples "
                  f"(r {r['row']['reg_r']:.2f}), brightness {100 * r['row']['brightness']:+.1f}%, "
                  f"{r['row']['bands_outside_null']} of 23 bands outside the moved outline")
    return pd.DataFrame(rows), pd.concat(bands, ignore_index=True)


def figure(sites: pd.DataFrame, bands: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    mc._style()
    fig, axes = plt.subplots(2, len(sites), figsize=(7.2, 3.9), sharex=True, sharey="row", constrained_layout=True)
    for j, s in enumerate(sites.itertuples()):
        b = bands[bands["name"] == s.name]
        for i, (val, lo, hi, colour) in enumerate([("colour", "null_lo", "null_hi", mc.BLUE),
                                                   ("image_vs_strip", "strip_lo", "strip_hi", mc.AQUA)]):
            ax = axes[i, j]
            ax.fill_between(b["band"], 100 * b[lo], 100 * b[hi], color="#c2c2c2", lw=0)
            ax.axhline(0, color="#8a8a8a", lw=0.6)
            ax.plot(b["band"], 100 * b[val], color=colour, lw=1.4, alpha=1 if s.interpreted else 0.45)
            ax.tick_params(labelsize=6.5, length=0)
            ax.grid(axis="y", color=mc.GRID, lw=0.5)
        note = "" if s.interpreted else "\n(at the strip's edge: not interpreted)"
        axes[0, j].set_title(f"{s.name}\nincidence {s.incidence:.0f}°, brightness {100 * s.brightness:+.1f}%{note}",
                             fontsize=6.5, loc="left", color=mc.INK)
        axes[1, j].set_xlabel("Band (blue to near-infrared)", fontsize=6.5)
    axes[0, 0].set_ylabel("Pure brain coral against none\n(colour, %)", fontsize=6.5)
    axes[1, 0].set_ylabel("Image against its strip\n(colour, %)", fontsize=6.5)
    axes[0, 0].set_ylim(-4, 4)
    axes[1, 0].set_ylim(-6, 6)
    fig.suptitle("Tianwen-1 MMS, visible bands: brain coral colour against its surroundings\n"
                 "Grey: the same outline moved within the image (top); blocks along the same strip (bottom), 95%",
                 fontsize=8.5, x=0.01, ha="left")
    mc._save(fig, "fig_mms_sites", bands)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="folder with a subfolder of Level 2B files per orbit")
    ap.add_argument("--cache", type=Path, default=Path("/tmp/mms"), help="folder for labels, thumbnails and GEO arrays")
    a = ap.parse_args()
    if not a.data.is_dir():
        raise SystemExit(f"{a.data} is not a folder")
    missing = [o for o in SITES if not (a.data / o).is_dir()]
    if missing:
        raise SystemExit(f"{a.data} has no folder for orbit(s) {', '.join(missing)}")
    sites, bands = run(a.data, a.cache)
    OUT.mkdir(parents=True, exist_ok=True)
    sites.round(5).to_csv(OUT / "sites.csv", index=False)
    bands.round(6).to_csv(OUT / "bands.csv", index=False)
    figure(sites, bands)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
