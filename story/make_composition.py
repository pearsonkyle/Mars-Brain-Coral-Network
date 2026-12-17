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


def _mms() -> dict:
    """Tianwen-1 MMS (visible bands only) at the four images a released strip crosses."""
    s = pd.read_csv(ROOT / "story" / "data" / "mms" / "sites.csv")
    b = pd.read_csv(ROOT / "story" / "data" / "mms" / "bands.csv")
    blue = b[b["band"] <= 4].groupby("name")["colour"].mean()
    return {
        "what": "Tianwen-1 MMS Level 2B, 23 visible bands (0.38 to 1.08 um, about 0.7 km a pixel): what a pixel of "
                "pure brain coral reads against one with none. No band beyond 1.1 um, so nothing on water, ice or "
                "clays. Band wavelengths are not published with the data: bands are counted by index.",
        "images": [{
            "image": r["name"], "orbit": int(r["orbit"]), "incidence": _r(r["incidence"], 3), "pixels": int(r["pixels"]),
            "at_strip_edge": bool(r["at_edge"]), "interpreted": bool(r["interpreted"]),
            "moved_lines": int(r["dline"]), "moved_samples": int(r["dsample"]), "registration_r": _r(r["reg_r"], 3),
            "brightness": _r(r["brightness"], 3),
            "brightness_moved_outline": [_r(r["brightness_lo"], 3), _r(r["brightness_hi"], 3)],
            "blue_bands_colour": _r(float(blue[r["name"]]), 3),
            "bands_outside_moved_outline": int(r["bands_outside_null"]),
            "bands_outside_strip_blocks": int(r["bands_outside_strip"]),
        } for r in s.to_dict("records")],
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
        "mms": _mms(),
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
