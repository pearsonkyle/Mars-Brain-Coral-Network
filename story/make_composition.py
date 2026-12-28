"""The composition results as one file for the site and its assistant (no network: reads the tables).

Reads story/data/crism/*.csv and story/data/omega/*.csv (written by make_crism.py, make_crism_spectra.py and
make_omega.py) and writes site/public/data/composition.json: the summary by vetting group, each image's CRISM
numbers with its registration, the reference fits and the OMEGA comparison.

    python story/make_composition.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "story"))

import make_crism as mc

OUT = ROOT / "site" / "public" / "data" / "composition.json"
OMEGA = ROOT / "story" / "data" / "omega"
KEY = ["BD1900R2", "BD1900R2_resid", "BD1500_2", "D2300", "BD2210_2", "SINDEX2", "OLINDEX3", "LCPINDEX2", "R770", "RBR",
       "BD530_2", "ISLOPE1"]


def _r(x: float, n: int = 5) -> float | None:
    return None if pd.isna(x) else float(f"{x:.{n}g}")


def _hemispheres(sites: pd.DataFrame) -> list[dict]:
    """Median place-minus-ring difference per map, vetting and hemisphere, with the number of places."""
    hem = sites["lat"].gt(0).map({True: "north", False: "south"}).rename("hemisphere")
    g = sites.groupby(["map", "vetting", hem])["difference"].agg(median="median", places="count").reset_index()
    return [{**r, "median": _r(r["median"], 4)} for r in g.to_dict("records")]


def _survey() -> dict:
    """CRISM multispectral survey tiles (181 m) at every vetted image with a mask that the strips cover."""
    d = ROOT / "story" / "data" / "crism"
    m, log = pd.read_csv(d / "survey_summary.csv"), pd.read_csv(d / "survey_log.csv")
    eq = pd.read_csv(d / "survey_equal_brightness.csv")
    t = pd.read_csv(d / "survey_inside_outside.csv")
    one = t[t["registered"]].drop_duplicates("name")
    return {
        "what": "CRISM multispectral survey map tiles (MRDR version 4, 181 m pixels, 60 summary parameters): pixels "
                "mostly brain coral against the rest of each image, over places; lo and hi are the 95% bootstrap "
                "range of the median; above_range and below_range count places outside the moved outline's range.",
        "outcomes": log["outcome"].value_counts().to_dict(),
        "registration": {"images": len(one), "median_moved_samples": float(one["dsample"].median()),
                         "median_moved_lines": float(one["dline"].median()), "pixel_m": 181},
        "summary_by_vetting": [{k: (_r(v) if isinstance(v, float) else v) for k, v in r.items()} for r in m.to_dict("records")],
        "confirmed_at_equal_brightness": [{k: (_r(v) if isinstance(v, float) else v) for k, v in r.items()}
                                          for r in eq.to_dict("records")],
        "images": sorted(one["name"]),
    }


def _mms() -> dict:
    """Tianwen-1 MMS (visible bands only) at the vetted images a released strip crosses."""
    s = pd.read_csv(ROOT / "story" / "data" / "mms" / "sites.csv")
    m = pd.read_csv(ROOT / "story" / "data" / "mms" / "summary.csv")
    use = s[s["interpreted"]]

    def group(g: pd.DataFrame) -> dict:
        b = g[g["band"] == 0].iloc[0]
        blue = g[g["band"].between(1, 4)]
        return {"images": int(b["images"]), "brightness_median": _r(b["median"], 3),
                "brightness_95": [_r(b["lo"], 3), _r(b["hi"], 3)], "brighter_in": int(b["positive"]),
                "blue_bands_median": _r(blue["median"].mean(), 3),
                "bands_whose_95_range_excludes_zero": int(((g["band"] > 0) & ((g["lo"] > 0) | (g["hi"] < 0))).sum())}

    return {
        "what": "Tianwen-1 MMS Level 2B, 23 visible bands (0.38 to 1.08 um, about 0.7 km a pixel): what a pixel of "
                "pure flagged ground reads against one with none, per image, then the median over images. No band "
                "beyond 1.1 um, so nothing on water, ice or clays. Band wavelengths are not published with the "
                "data: bands are counted by index.",
        "pairs_of_image_and_strip": len(s), "interpreted_pairs": len(use),
        "not_interpreted": "at a strip's edge, too few pixels, or no clear match to HiRISE brightness",
        "by_vetting": {k: group(g) for k, g in m.groupby("vetting")},
        "images": {n: {"vetting": g["vetting"].iloc[0], "strips": len(g), "incidence": _r(g["incidence"].mean(), 3),
                       "brightness": _r(g["brightness"].mean(), 3)} for n, g in use.groupby("name")},
    }


def _cassis() -> dict:
    """CaSSIS colour images at the vetted sites with a calibrated image in ESA's archive."""
    r = pd.read_csv(ROOT / "story" / "data" / "cassis" / "sites.csv")
    p = pd.read_csv(ROOT / "story" / "data" / "cassis" / "placements.csv")
    m = pd.read_csv(ROOT / "story" / "data" / "cassis" / "summary.csv")
    return {
        "what": "ExoMars TGO CaSSIS calibrated stitched images (BLU 0.50, PAN 0.68, RED 0.84, NIR 0.94 um, about "
                "4.6 m a pixel), placed on HiRISE by matching brightness and averaged over the classifier's tiles: "
                "flagged tiles against the image's other tiles. The archive stretches every image to 1-255 on its "
                "own, so all numbers are in units of the image's scatter, never percent or reflectance, and colour "
                "is the shortest filter's departure from a line in the longest. Nothing beyond 1 um: no water, ice "
                "or clay bands.",
        "images_tried": int(p["name"].nunique()), "images_placed": int(p[p["placed"]]["name"].nunique()),
        "files_tried": len(p), "files_placed": int(p["placed"].sum()),
        "not_placed": "no clear match to the HiRISE browse image (little overlap, or different lighting)",
        "by_vetting": {v: {k: {c: (_r(x[c], 3) if c in ("median", "lowest", "highest") else int(x[c]))
                               for c in ("images", "median", "lowest", "highest", "positive", "with_null", "above_null", "below_null")}
                           for k, x in g.set_index("kind").iterrows()} for v, g in m.groupby("vetting")},
        "images": {n: {"vetting": g["vetting"].iloc[0],
                       "comparisons": {x["measure"]: {"z": _r(x["z"], 3), "null_95": [_r(x["null_lo"], 3), _r(x["null_hi"], 3)]}
                                       for x in g.to_dict("records")}} for n, g in r.groupby("name")},
    }


def _compare() -> dict:
    """Agreement between instruments, image by image (story/make_instrument_comparison.py)."""
    p = pd.read_csv(ROOT / "story" / "data" / "compare" / "pairs.csv")
    t = pd.read_csv(ROOT / "story" / "data" / "compare" / "by_image.csv")
    cols = [c for c in t.columns if c not in ("name", "lat", "lon", "vetting")]
    return {
        "what": "Per HiRISE image, flagged ground minus the rest of the image in each instrument; for a pair of "
                "instruments the images both measured, Spearman rank correlation (p by shuffling) and how many "
                "agree in sign. Ranks, because units and pixel sizes differ. Eleven pairs: one p near 0.05 is "
                "expected by chance. Agreement shows the instruments see the same ground alike, not that the "
                "difference is brain coral.",
        "images_measured": {c: int(t[c].notna().sum()) for c in cols},
        "pairs": {g: [{"a": r["a"], "b": r["b"], "images": int(r["n"]), "rho": _r(r["rho"], 3), "p": _r(r["p"], 3),
                       "same_sign": int(r["same_sign"]), "expectation": r["expectation"]} for r in x.to_dict("records")]
                  for g, x in p.groupby("images")},
    }


def build() -> dict:
    t = pd.read_csv(mc.TABLE)
    s = mc.summary_table(mc.places(t))
    one = t.drop_duplicates("name").set_index("name")
    images = {}
    for name, g in t.groupby("name"):
        o = one.loc[name]
        images[name] = {
            "vetting": o["vetting"], "crism_product": o["product"][:11].upper(), "ls": _r(o["ls"], 4),
            "incidence": _r(o["incidence"], 3), "moved_east_m": _r(o["shift_east_m"], 3),
            "moved_north_m": _r(o["shift_north_m"], 3), "registered": bool(o["registered"]),
            "brain_minus_rest": {r["factor"]: {"difference": _r(r["difference"]), "inside": _r(r["inside"]),
                                               "moved_outline_95": [_r(r["random_lo"]), _r(r["random_hi"])]}
                                 for _, r in g[g["factor"].isin(KEY)].iterrows()},
        }
    fits = pd.read_csv(mc.TABLE.parent / "reference_fit.csv")
    depths = pd.read_csv(mc.TABLE.parent / "reference_depths.csv").set_index("reference")
    refs = {m: {"strength_min": _r(g["strength"].min(), 3), "strength_max": _r(g["strength"].max(), 3),
                "outside_moved_outline": int(g["outside"].sum())} for m, g in fits.groupby("reference")}
    om = pd.read_csv(OMEGA / "summary.csv")
    hyd = pd.read_csv(OMEGA / "hydrous.csv").groupby("vetting")["nearest_hydrous_deg"].median()
    return {
        "generated_by": "story/make_composition.py",
        "what": "Near-infrared composition at brain coral: CRISM (18-36 m, inside the classifier's outline against "
                "the rest of the image) and OMEGA (1.5 km, each image against the ground 60-180 km around it). "
                "Both see the top millimetre only. Band depths are fractions.",
        "crism": {
            "summary_by_vetting": [{k: (_r(v) if isinstance(v, float) else v) for k, v in r.items()}
                                   for r in s[s["factor"].isin(KEY)].to_dict("records")],
            "registration": {"scenes": int(one["registered"].sum()), "of": len(one),
                             "median_moved_east_m": _r(one["shift_east_m"].median(), 3),
                             "median_moved_north_m": _r(one["shift_north_m"].median(), 3)},
            "archive_check_max": _r(t["archive_check"].max(), 2),
            "images": images,
        },
        "references": {
            "what": "Share of each CRISM type spectrum's band pattern in the ratio spectrum brain coral / rest "
                    "(1 = the type location itself), over the images fitted.",
            "images": sorted(fits["image"].unique()), "fits": len(fits), "fits_outside_moved_outline": int(fits["outside"].sum()),
            "by_reference": refs,
            "type_location_band_depths": {m: {k: _r(depths.loc[m, k], 3) for k in ("bd1500", "bd1930", "bd2300")}
                                          for m in ("h2o_ice", "gypsum", "poly_hyd_sulf", "mg_smectite", "hydrated_silica")},
        },
        "survey": _survey(),
        "mms": _mms(),
        "cassis": _cassis(),
        "compare": _compare(),
        "omega": {
            "summary": [{k: (_r(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in om.to_dict("records")],
            "latitude_bands": pd.read_csv(OMEGA / "bands.csv").round(4).to_dict("records"),
            "by_hemisphere": _hemispheres(pd.read_csv(OMEGA / "sites.csv")),
            "median_degrees_to_nearest_hydrous_detection": {k: _r(v, 3) for k, v in hyd.items()},
        },
    }


def main() -> None:
    OUT.write_text(json.dumps(build(), indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
