"""Does brain coral's spectral difference follow anything the formation story cares about?

Takes the CRISM survey's confirmed places (story/data/crism/survey_inside_outside.csv: brain coral minus the rest
of the same image, per summary parameter) and asks whether the size of the difference goes with latitude, with
the ice the SWIM maps place at three depths, with the neutron spectrometer's hydrogen, or with dust (albedo,
thermal inertia). A coat of dust laid down today should not care about buried ice; a surface that still
exchanges with ice below might.

    python3 story/make_spectral_trends.py

It also asks whether images where brain coral is colder at night, or has lower thermal inertia, than the rest of
the image (story/data/thermal_by_site.csv) are the images where it is brighter: a dust coat predicts both at once.

Writes story/data/crism/survey_trends.csv: one row per parameter and property, Spearman's rank correlation with
its p value. 36 tests are made, so one or two p values near 0.05 are expected by chance.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "story"))

import make_crism as mc

DATA = ROOT / "story" / "data"
FACTORS = {"R770": "brightness (0.77 µm)", "ISLOPE1": "infrared slope", "BD1900R2": "1.9 µm bound water", "BD3000": "3 µm water"}
PROPERTIES = {
    "abs_lat": "latitude from the equator (°)", "albedo": "TES albedo", "thermal_inertia": "thermal inertia",
    "ci_0_1": "SWIM ice consistency, 0 to 1 m", "ci_1_5": "SWIM ice consistency, 1 to 5 m", "ci_5": "SWIM ice consistency, below 5 m",
    "grs_h2o_2deg": "GRS water-equivalent hydrogen (%)",
}


def trend(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Spearman's rank correlation over the pairs where both are finite."""
    from scipy.stats import spearmanr

    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 8 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return {"places": int(ok.sum()), "rho": np.nan, "p": np.nan}
    r = spearmanr(x[ok], y[ok])
    return {"places": int(ok.sum()), "rho": float(r.statistic), "p": float(r.pvalue)}


def site_properties() -> pd.DataFrame:
    v = pd.read_csv(DATA / "vetted_sites_thermal_inertia.csv")[["name", "albedo", "thermal_inertia"]]
    e = pd.read_csv(DATA / "images_env.csv.gz").rename(columns={"id": "name"})[["name", "ci_0_1", "ci_1_5", "ci_5"]]
    g = pd.read_csv(DATA / "ice_by_image.csv.gz").rename(columns={"id": "name"})[["name", "grs_h2o_2deg"]]
    return v.merge(e, on="name", how="left").merge(g, on="name", how="left")


def run(vetting: str = "yes") -> pd.DataFrame:
    t = pd.read_csv(DATA / "crism" / "survey_inside_outside.csv")
    pl = mc.places(t[t["registered"] & (t["vetting"] == vetting)])
    pl["first"] = pl["name"].str.split(" + ", regex=False).str[0]  # a place's images share their surroundings
    pl = pl.merge(site_properties().rename(columns={"name": "first"}), on="first", how="left")
    pl["abs_lat"] = pl["lat"].abs()
    rows = []
    for f, f_label in FACTORS.items():
        g = pl[pl["factor"] == f]
        for p, p_label in PROPERTIES.items():
            rows.append({"factor": f, "what": f_label, "property": p, "against": p_label,
                         **trend(g[p].to_numpy(float), g["difference"].to_numpy(float))})
    out = pd.DataFrame(rows)
    out["passes_bonferroni"] = out["p"] < 0.05 / len(out)
    return out


THERMAL = {"themis_night_dt": "night temperature, brain coral minus rest (K)", "themis_ti": "thermal inertia, brain coral minus rest"}


def thermal(vetting: str = "yes") -> pd.DataFrame:
    """Per image: the thermal difference inside the image against the spectral one."""
    th = pd.read_csv(DATA / "thermal_by_site.csv")
    th = th[th["vetting"] == vetting].assign(thermal=lambda d: d["inside"] - d["around"])
    t = pd.read_csv(DATA / "crism" / "survey_inside_outside.csv")
    t = t[t["registered"]]
    rows = []
    for f, f_label in FACTORS.items():
        for p, p_label in THERMAL.items():
            m = th[th["factor"] == p][["name", "thermal"]].merge(t[t["factor"] == f][["name", "difference"]], on="name")
            rows.append({"factor": f, "what": f_label, "property": p, "against": p_label,
                         **trend(m["thermal"].to_numpy(float), m["difference"].to_numpy(float))})
    return pd.DataFrame(rows)


def main() -> None:
    out = pd.concat([run().drop(columns="passes_bonferroni"), thermal()], ignore_index=True)
    out["passes_bonferroni"] = out["p"] < 0.05 / len(out)
    out.round(4).to_csv(DATA / "crism" / "survey_trends.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
