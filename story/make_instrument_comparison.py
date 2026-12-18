"""Do the instruments agree with each other, image by image?

Every dataset of this study gives, per HiRISE image, how the ground the classifier flags differs from the rest of
that image. This puts them side by side (one row per image) and asks of each pair of instruments: over the images
both measured, do they rank the images alike and agree on the sign? (brainterrain.agree; ranks, because units,
pixel sizes and seasons differ.)

    python3 story/make_instrument_comparison.py

Reads the tables the other scripts wrote (story/data/crism, mms, cassis, omega, thermal_by_site.csv); writes
story/data/compare/by_image.csv, pairs.csv and fig_instrument_comparison.*. No downloads.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))
sys.path.insert(0, str(ROOT / "story"))

import make_crism as mc
from brainterrain import agree

DATA = ROOT / "story" / "data"
OUT = DATA / "compare"
# column: (what it is, unit of the difference)
COLUMNS = {
    "crism_targeted_bright": ("CRISM targeted, brightness at 0.77 µm (18 to 36 m pixels)", "relative"),
    "crism_survey_bright": ("CRISM survey, brightness at 0.77 µm (181 m)", "relative"),
    "cassis_bright": ("CaSSIS, brightness (4.6 m, median of its filters)", "image scatters"),
    "mms_bright": ("Tianwen-1 MMS, brightness over 23 visible bands (0.7 km)", "relative"),
    "omega_albedo": ("OMEGA albedo, the place against the ring 60 to 180 km around", "albedo"),
    "crism_targeted_water": ("CRISM targeted, 1.9 µm band depth", "band depth"),
    "crism_survey_water": ("CRISM survey, 1.9 µm band depth", "band depth"),
    "themis_night": ("THEMIS night temperature", "K"),
    "themis_inertia": ("THEMIS thermal inertia", "relative"),
}
# pair: what agreement would mean
PAIRS = [
    ("crism_survey_bright", "crism_targeted_bright", "the same instrument at two pixel sizes: should agree"),
    ("crism_survey_bright", "cassis_bright", "brightness from two cameras: should agree"),
    ("crism_targeted_bright", "cassis_bright", "brightness from two cameras: should agree"),
    ("crism_survey_bright", "mms_bright", "brightness from two spectrometers: should agree"),
    ("cassis_bright", "mms_bright", "brightness from two instruments: should agree"),
    ("crism_survey_water", "crism_targeted_water", "the 1.9 µm band at two pixel sizes: agrees only if there is a signal"),
    ("themis_night", "mms_bright", "a dust coat is brighter and colder at night: opposite signs expected"),
    ("themis_night", "crism_survey_bright", "a dust coat is brighter and colder at night: opposite signs expected"),
    ("themis_night", "cassis_bright", "a dust coat is brighter and colder at night: opposite signs expected"),
    ("themis_inertia", "crism_survey_bright", "a dust coat is brighter with lower thermal inertia: opposite signs expected"),
    ("themis_night", "themis_inertia", "colder nights and lower thermal inertia are one measurement seen twice: should agree"),
]


def _relative(t: pd.DataFrame, factor: str) -> pd.Series:
    g = t[t["factor"] == factor]
    return (g["difference"] / g["around"]).groupby(g["name"]).mean()


def _absolute(t: pd.DataFrame, factor: str) -> pd.Series:
    g = t[t["factor"] == factor]
    return g.groupby("name")["difference"].mean()


def by_image() -> pd.DataFrame:
    """One row per vetted image, one column per instrument; empty where the instrument did not measure it."""
    vet = pd.read_csv(DATA / "vetted_sites_thermal_inertia.csv")[["name", "lat", "lon", "vetting"]].set_index("name")
    tg = pd.read_csv(DATA / "crism" / "inside_outside.csv")
    tg = tg[tg["registered"]]
    sv = pd.read_csv(DATA / "crism" / "survey_inside_outside.csv")
    sv = sv[sv["registered"]]
    mm = pd.read_csv(DATA / "mms" / "sites.csv")
    cs = pd.read_csv(DATA / "cassis" / "sites.csv")
    om = pd.read_csv(DATA / "omega" / "sites.csv")
    th = pd.read_csv(DATA / "thermal_by_site.csv").assign(difference=lambda d: d["inside"] - d["around"])
    cols = {
        "crism_targeted_bright": _relative(tg, "R770"), "crism_survey_bright": _relative(sv, "R770"),
        "cassis_bright": cs[cs["kind"] == "brightness"].groupby("name")["z"].median(),
        "mms_bright": mm[mm["interpreted"]].groupby("name")["brightness"].mean(),
        "omega_albedo": _absolute(om.rename(columns={"map": "factor"}), "albedo_r1080"),
        "crism_targeted_water": _absolute(tg, "BD1900R2"), "crism_survey_water": _absolute(sv, "BD1900R2"),
        "themis_night": _absolute(th, "themis_night_dt"), "themis_inertia": _relative(th, "themis_ti"),
    }
    out = vet.join(pd.DataFrame(cols)[list(COLUMNS)])
    return out[out[list(COLUMNS)].notna().any(axis=1)].reset_index()


def pair_table(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, g in (("confirmed", t[t["vetting"] == "yes"]), ("all vetted", t)):
        cols = {c: g[c].to_numpy(float) for c in COLUMNS}
        for r, (_, _, expect) in zip(agree.pairs(cols, [(a, b) for a, b, _ in PAIRS]), PAIRS, strict=True):
            rows.append({"images": group, **r, "expectation": expect})
    return pd.DataFrame(rows)


def figure(t: pd.DataFrame, pairs: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    mc._style()
    show = [("crism_survey_bright", "crism_targeted_bright"), ("crism_survey_bright", "cassis_bright"),
            ("crism_survey_bright", "mms_bright"), ("themis_night", "mms_bright"), ("themis_night", "crism_survey_bright"),
            ("themis_night", "themis_inertia")]
    scale = {"relative": (100, "%"), "image scatters": (1, "image scatters"), "K": (1, "K"), "albedo": (1, ""), "band depth": (100, "%")}
    short = {"crism_targeted_bright": "CRISM targeted brightness", "crism_survey_bright": "CRISM survey brightness",
             "cassis_bright": "CaSSIS brightness", "mms_bright": "Tianwen-1 brightness", "themis_night": "THEMIS night temperature",
             "themis_inertia": "THEMIS thermal inertia"}
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9), constrained_layout=True)
    for ax, (a, b) in zip(axes.ravel(), show, strict=True):
        ka, ua = scale[COLUMNS[a][1]]
        kb, ub = scale[COLUMNS[b][1]]
        ax.axhline(0, color="#8a8a8a", lw=0.6)
        ax.axvline(0, color="#8a8a8a", lw=0.6)
        for g in ("no", "maybe", "yes"):
            m = t[(t["vetting"] == g) & t[a].notna() & t[b].notna()]
            ax.plot(ka * m[a], kb * m[b], "o", ms=3.4, color=mc.COLOR[g], mec="white", mew=0.5, alpha=0.9)
        r = pairs[(pairs["images"] == "confirmed") & (pairs["a"] == a) & (pairs["b"] == b)].iloc[0]
        note = f"confirmed: {int(r['n'])} images" + (f", ρ {r['rho']:+.2f} (p {r['p']:.2g})" if np.isfinite(r["rho"]) else ", too few to rank")
        ax.set_title(note, fontsize=6.5, loc="left", color=mc.INK)
        ax.set_xlabel(f"{short[a]} ({ua})", fontsize=6.5)
        ax.set_ylabel(f"{short[b]} ({ub})", fontsize=6.5)
        ax.tick_params(labelsize=6.5, length=0)
        ax.grid(color=mc.GRID, lw=0.5)
    from matplotlib.lines import Line2D

    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=mc.COLOR[g], ms=4, label=mc.VETTING[g]) for g in ("yes", "maybe", "no")],
               fontsize=6.5, frameon=False, loc="outside lower center", ncols=3)
    fig.suptitle("One instrument against another: flagged ground minus the rest of each image\n"
                 "A point is a HiRISE image both instruments measured", fontsize=8.5, x=0.01, ha="left")
    mc._save(fig, "fig_instrument_comparison", t)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t = by_image()
    t.round(6).to_csv(OUT / "by_image.csv", index=False)
    pairs = pair_table(t)
    pairs.round(4).to_csv(OUT / "pairs.csv", index=False)
    figure(t, pairs)
    print(pairs.round(3).drop(columns="expectation").to_string(index=False))
    print(t[list(COLUMNS)].notna().sum().to_string())


if __name__ == "__main__":
    main()
