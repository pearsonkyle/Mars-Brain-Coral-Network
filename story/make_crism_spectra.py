"""CRISM spectra of brain coral over its surroundings, against the CRISM team's type spectra.

For a few images the I/F cube is read between 1.0 and 2.65 um (every second channel), registered to the HiRISE
image and averaged onto the classifier's tiles like the summary parameters (python/examples/07). Per channel the
median over brain coral tiles is divided by the median over the other tiles: a ratio spectrum, the same kind of
quantity as the ratioed type spectra of the MICA library (Viviano-Beck et al. 2014), where each mineral's type
location is divided by bland ground of the same scene. Each reference's band pattern is then fitted to the ratio
spectrum (brainterrain.crism.template_strength: 1 = the type location itself, 0 = none), with the same fit on the
outline moved elsewhere in the image as the null.

  story/data/crism/type_spectra.json      the 31 type spectra, 1.0-2.65 um (PDS Geosciences Node, mrocr_8001)
  story/data/crism/ratio_spectra.csv      per image and channel: ratio, and the moved outline's 95% range
  story/data/crism/reference_fit.csv      per image and reference: strength, the moved outline's 95% range
  story/data/crism/reference_depths.csv   band depths of the type locations against brain coral (positive control)
  story/figures/fig_crism_spectra.*       the figure

About 370 MB is read per image by HTTP range and kept in --cache.

    python story/make_crism_spectra.py --cache /tmp/crism_cache [--images ESP_016782_2205 ...]
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))
sys.path.insert(0, str(ROOT / "story"))

import make_crism as mc
from brainterrain import crism, pds

DATA = ROOT / "story" / "data" / "crism"
TYPES = "https://pds-geosciences.wustl.edu/mro/mro-m-crism-4-typespec-v1/mrocr_8001/data"
MINERALS = [
    "h2o_ice", "co2_ice", "gypsum", "bassanite", "poly_hyd_sulf", "mono_hyd_sulf", "jarosite", "alunite",
    "hydrox_fe_sulf", "mg_smectite", "fe_smectite", "al_smectite", "kaolinite", "chlorite", "serpentine", "talc",
    "illite_muscovite", "margarite", "prehnite", "epidote", "analcime", "hydrated_silica", "mg_carbonate",
    "fe_ca_carbonate", "chloride", "hematite", "mg_olivine", "fe_olivine", "lcp", "hcp", "plagioclase",
]
SHOWN = ["h2o_ice", "gypsum", "poly_hyd_sulf", "mg_smectite", "hydrated_silica", "mg_olivine", "lcp", "hcp"]
NAMES = {
    "h2o_ice": "Water ice", "co2_ice": "CO2 ice", "gypsum": "Gypsum", "bassanite": "Bassanite",
    "poly_hyd_sulf": "Polyhydrated sulfate", "mono_hyd_sulf": "Monohydrated sulfate", "jarosite": "Jarosite",
    "alunite": "Alunite", "hydrox_fe_sulf": "Hydroxylated Fe sulfate", "mg_smectite": "Mg smectite",
    "fe_smectite": "Fe smectite", "al_smectite": "Al smectite", "kaolinite": "Kaolinite", "chlorite": "Chlorite",
    "serpentine": "Serpentine", "talc": "Talc", "illite_muscovite": "Illite / muscovite", "margarite": "Margarite",
    "prehnite": "Prehnite", "epidote": "Epidote", "analcime": "Analcime", "hydrated_silica": "Hydrated silica",
    "mg_carbonate": "Mg carbonate", "fe_ca_carbonate": "Fe/Ca carbonate", "chloride": "Chloride",
    "hematite": "Hematite", "mg_olivine": "Mg olivine", "fe_olivine": "Fe olivine", "lcp": "Low-Ca pyroxene",
    "hcp": "High-Ca pyroxene", "plagioclase": "Plagioclase",
}
DEFAULT_IMAGES = ["ESP_016782_2205", "ESP_053483_2220", "ESP_025280_2155", "ESP_017169_2235", "ESP_017085_2200"]
WL_RANGE = (1000.0, 2650.0)
# CO2 gas at 2.0 um survives the archive's correction where brain coral and the rest differ in elevation
GAS = (1960.0, 2090.0)


def type_spectra(cache: Path | None, ex) -> dict[str, dict[str, list]]:
    """The type spectra between 1.0 and 2.65 um; the repository's copy, else the archive's files."""
    f = DATA / "type_spectra.json"
    if f.exists():
        return json.loads(f.read_text())
    out = {}
    for m in MINERALS:
        text = ex.cached(f"{TYPES}/crism_typespec_{m}.tab", cache and cache / f"crism_typespec_{m}.tab").decode("ascii")
        t = crism.parse_type_spectrum(text)
        ok = (t["wl"] > WL_RANGE[0]) & (t["wl"] < WL_RANGE[1])
        out[m] = {k: [None if not np.isfinite(x) else round(float(x), 5) for x in t[k][ok]]
                  for k in ("wl", "ratio", "numerator")}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"source": f"{TYPES} (MRO-M-CRISM-4-TYPESPEC-V1.0; Viviano-Beck et al. 2014)",
                             "units": "wl in nm; ratio = type location / bland ground; numerator = I/F",
                             "spectra": out}) + "\n")
    return json.loads(f.read_text())


def on_grid(ref: dict[str, list], wl: np.ndarray, key: str = "ratio") -> np.ndarray:
    """A reference spectrum at the cube's wavelengths (linear interpolation over its finite channels)."""
    w = np.array(ref["wl"], float)
    v = np.array([np.nan if x is None else x for x in ref[key]], float)
    ok = np.isfinite(v)
    out = np.interp(wl, w[ok], v[ok])
    out[(wl < w[ok].min()) | (wl > w[ok].max())] = np.nan
    return out


def cube(label_url: str, cache: Path, ex) -> tuple[np.ndarray, np.ndarray]:
    """Wavelengths (nm) and I/F between 1.0 and 2.65 um, every second channel; cached as float16."""
    stem = ex.sibling(label_url, "if", "img").rsplit("/", 1)[1].removesuffix(".img")
    f = cache / f"{stem}_cube.npz"
    if f.exists():
        with np.load(f) as z:
            return z["wl"], z["cube"].astype(np.float32)
    sr = ex.sibling(label_url, "sr", "img")
    lab = crism.parse_mtrdr_label(ex.cached(sr[:-4] + ".lbl", None).decode("latin-1"))
    wl = crism.parse_wavelengths(ex.get(ex.sibling(label_url, "wv", "tab")).decode("latin-1"))
    sel = np.where((wl > WL_RANGE[0]) & (wl < WL_RANGE[1]))[0][::2]
    fetch = ex.http_range(ex.sibling(label_url, "if", "img"))
    data = np.stack([crism.clean(crism.read_band(fetch, int(b), lab["LINES"], lab["LINE_SAMPLES"])).astype(np.float16)
                     for b in sel])
    np.savez(f, wl=wl[sel], cube=data)
    return wl[sel], data.astype(np.float32)


def tile_spectra(scene: dict, wl: np.ndarray, data: np.ndarray, min_cover: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean I/F per classifier tile and channel (registered), and the tiles with enough CRISM pixels."""
    lab, geo, brain = scene["lab"], scene["geo"], scene["brain"]
    r, c = np.mgrid[0 : lab["LINES"], 0 : lab["LINE_SAMPLES"]]
    lat, lon = crism.geometry(lab).pixel_to_latlon(r.ravel() + 0.5, c.ravel() + 0.5)
    tiles = np.empty((len(wl), *brain.shape))
    count = None
    for k in range(len(wl)):
        tiles[k], n = crism.tile_means(geo, brain.shape, lat, lon, data[k].ravel(), shift_px=scene["reg"]["shift_px"])
        count = n if count is None else np.minimum(count, n)
    return tiles, scene["valid"] & (count >= min_cover * crism.expected_pixels(geo, lab))


def fit_references(wl: np.ndarray, ratio: np.ndarray, null: np.ndarray, refs: dict) -> list[dict]:
    keep = (wl < GAS[0]) | (wl > GAS[1])
    rows = []
    for m, ref in refs.items():
        t = on_grid(ref, wl)
        c = crism.template_strength(wl[keep], ratio[keep], t[keep])
        cn = [crism.template_strength(wl[keep], r[keep], t[keep]) for r in null]
        lo, hi = np.percentile(cn, [2.5, 97.5])
        rows.append({"reference": m, "strength": c, "null_lo": float(lo), "null_hi": float(hi),
                     "outside": bool(c < lo or c > hi)})
    return rows


def reference_depths(refs: dict) -> pd.DataFrame:
    """What the pipeline's band depths read at the type locations: the size of a real detection."""
    rows = []
    for m, ref in refs.items():
        w = np.array(ref["wl"], float)
        v = np.array([np.nan if x is None else x for x in ref["numerator"]], float)
        ok = np.isfinite(v)
        if ok.sum() < 50:
            continue
        rows.append({"reference": m, "name": NAMES[m],
                     "bd1500": float(crism.band_depth(w[ok], v[ok], 1500, 1367, 1808)),
                     "bd1930": float(crism.bd1930(w[ok], v[ok])),
                     "bd2300": float(crism.band_depth(w[ok], v[ok], 2300, 2140, 2530))})
    return pd.DataFrame(rows)


def run(cache: Path, images: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    ex = mc.example()
    refs = type_spectra(cache, ex)["spectra"]
    cov = mc.best_products(mc.read_coverage(mc.COVERAGE)).set_index("image_id")
    spectra, fits, keep = [], [], {}
    for obs in images:
        ex.check_obs(obs)
        if obs not in cov.index:
            raise SystemExit(f"{obs}: no CRISM scene in {mc.COVERAGE.name}")
        c = cov.loc[obs]
        label = ex.cached(f"{ex.HIRISE}/RDR/{ex.hirise_dir(obs)}/{obs}_RED.LBL", cache / f"{obs}_RED.LBL")
        geo = pds.HiriseGeometry.from_label(label.decode("latin-1"))
        brain, valid, thumb = ex.repo_mask(obs, cache)
        lab, params = ex.load_scene(c["label_url"], cache, log=lambda *_: None)
        scene = {"lab": lab, "geo": geo, "brain": brain, "valid": valid,
                 "reg": ex.register_scene(geo, brain.shape, thumb, lab, params["R770"])}
        wl, data = cube(c["label_url"], cache, ex)
        tiles, use = tile_spectra(scene, wl, data, ex.MIN_COVER)
        ratio = crism.ratio_spectrum(tiles, brain, use)
        null = crism.moved_ratio_spectra(tiles, brain, use)
        lo, hi = np.percentile(null, [2.5, 97.5], axis=0)
        # the shape alone: each spectrum over its own smooth continuum, so a brightness difference drops out
        shape = crism.continuum_removed(wl, ratio)
        slo, shi = np.percentile([crism.continuum_removed(wl, r) for r in null], [2.5, 97.5], axis=0)
        for k in range(len(wl)):
            spectra.append({"image": obs, "vetting": c["vetting"], "product": c["product"][:11].upper(),
                            "wavelength_nm": wl[k], "ratio": ratio[k], "moved_lo": lo[k], "moved_hi": hi[k],
                            "shape": shape[k], "shape_moved_lo": slo[k], "shape_moved_hi": shi[k]})
        for row in fit_references(wl, ratio, null, refs):
            fits.append({"image": obs, "vetting": c["vetting"], **row})
        keep[obs] = {"wl": wl, "ratio": shape, "lo": slo, "hi": shi, "level": float(np.median(ratio)), "vetting": c["vetting"],
                     "product": c["product"][:11].upper(), "brain_tiles": int((use & brain).sum())}
        print(f"{obs} {c['vetting']}: {int((use & brain).sum())} brain coral tiles, {len(wl)} channels", flush=True)
    return pd.DataFrame(spectra), pd.DataFrame(fits), {"refs": refs, "scenes": keep}


def figure(fits: pd.DataFrame, got: dict) -> None:
    import matplotlib.pyplot as plt

    mc._style()
    scenes, refs = got["scenes"], got["refs"]
    n = len(scenes)
    height = 1.05 * n + 3.6
    fig = plt.figure(figsize=(7.2, height))
    top, bottom = 1 - 0.85 / height, 0.5 / height
    gs = fig.add_gridspec(n + 1, 1, left=0.07, right=0.50, top=top, bottom=bottom, hspace=0.55,
                          height_ratios=[1.0] * n + [2.0])
    gsr = fig.add_gridspec(1, 1, left=0.73, right=0.985, top=top, bottom=bottom)
    out = []
    for k, (obs, s) in enumerate(scenes.items()):
        ax = fig.add_subplot(gs[k, 0])
        wl = s["wl"] / 1000
        ax.axvspan(mc_gas()[0], mc_gas()[1], color="#f3f3f3", lw=0)
        ax.fill_between(wl, (s["lo"] - 1) * 100, (s["hi"] - 1) * 100, color="#c2c2c2", lw=0,
                        label="Same outline moved elsewhere (95%)")
        ax.plot(wl, (s["ratio"] - 1) * 100, color=mc.COLOR[s["vetting"]], lw=1.2,
                label="Brain coral / rest of the image, continuum removed")
        ax.axhline(0, color="#c2c2c2", lw=0.6)
        kind = {"yes": "confirmed", "maybe": "maybe", "no": "rejected, control"}[s["vetting"]]
        ax.set_title(f"{obs} ({kind}); brightness {(s['level'] - 1) * 100:+.1f}%", fontsize=7, loc="left", color=mc.INK)
        ax.set_ylabel("%", fontsize=7)
        ax.set_ylim(-0.6, 0.6)
        ax.tick_params(labelsize=6.5, length=0)
        ax.grid(axis="y", color=mc.GRID, lw=0.5)
        if k < n - 1:
            ax.set_xticklabels([])
        if k == 0:
            fig.legend(*ax.get_legend_handles_labels(), fontsize=6.5, loc="upper left", ncols=2,
                       bbox_to_anchor=(0.005, 1 - 0.28 / height))
    axr = fig.add_subplot(gs[n, 0])
    for j, m in enumerate(SHOWN[:5]):
        t = on_grid(refs[m], next(iter(scenes.values()))["wl"])
        axr.plot(next(iter(scenes.values()))["wl"] / 1000, (t / np.nanmedian(t) - 1) * 100 - 45 * j, color=mc.INK2, lw=0.9)
        axr.text(2.64, -45 * j + 8, NAMES[m], fontsize=6, color=mc.INK, va="bottom", ha="right")
    axr.axvspan(mc_gas()[0], mc_gas()[1], color="#f3f3f3", lw=0)
    axr.set_yticks([])
    axr.set_title("Type spectra of the CRISM library (bands of 10 to 60%)", fontsize=7, loc="left",
                  color=mc.INK)
    axr.set_xlabel("Wavelength (µm)", fontsize=7)
    axr.tick_params(labelsize=6.5, length=0)
    for sp in ("left",):
        axr.spines[sp].set_visible(False)
    axd = fig.add_subplot(gsr[0, 0])
    order = [m for m in MINERALS if m in set(fits["reference"])]
    y = {m: i for i, m in enumerate(order)}
    for m in order:
        g = fits[fits["reference"] == m]
        axd.plot([g["null_lo"].min() * 100, g["null_hi"].max() * 100], [y[m], y[m]], color="#c2c2c2", lw=4,
                 solid_capstyle="round", zorder=1)
        for _, r in g.iterrows():
            axd.plot(r["strength"] * 100, y[m], "o", ms=4, color=mc.COLOR[r["vetting"]], mec="white", mew=0.6, zorder=3)
            out.append(dict(r))
    axd.axvline(0, color="#c2c2c2", lw=0.6)
    axd.set_yticks(range(len(order)), [NAMES[m] for m in order], fontsize=6.5)
    axd.invert_yaxis()
    axd.set_xlabel("Share of the reference's bands (%)", fontsize=7)
    axd.tick_params(labelsize=6.5, length=0)
    axd.grid(axis="x", color=mc.GRID, lw=0.5)
    axd.set_title("Each reference fitted to the spectra\n(dots: images; grey: moved outline)",
                  fontsize=7, loc="right", color=mc.INK)
    fig.suptitle("Brain coral over its surroundings, 1.0 to 2.65 µm: no band of any reference mineral or ice",
                 fontsize=9, x=0.01, ha="left")
    mc._save(fig, "fig_crism_spectra", pd.DataFrame(out))
    plt.close(fig)


def mc_gas() -> tuple[float, float]:
    return GAS[0] / 1000, GAS[1] / 1000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--images", nargs="+", default=DEFAULT_IMAGES)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        spectra, fits, got = run(a.cache, a.images)
    spectra.to_csv(DATA / "ratio_spectra.csv", index=False, float_format="%.6g")
    fits.to_csv(DATA / "reference_fit.csv", index=False, float_format="%.5g")
    reference_depths(got["refs"]).to_csv(DATA / "reference_depths.csv", index=False, float_format="%.4g")
    print(fits.pivot(index="reference", columns="image", values="strength").round(4).to_string())
    print(f"{int(fits['outside'].sum())} of {len(fits)} fits outside the moved outline's range")
    if not a.no_figures:
        figure(fits, got)


if __name__ == "__main__":
    main()
