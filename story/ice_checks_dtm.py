"""Two checks of buried ice at the terrain-model sites, from tables already in the repository.

1. Season. Ice within the reach of the yearly heat wave (tens of centimetres) stores summer heat and gives
   it back: the ground above it is warmer at night in autumn and winter, and colder in spring and summer,
   than ground without it (Bandfield & Feldman 2008). If brain coral sat over shallower ice than the ground
   beside it, its night temperature less the outside's would be higher in the cooling half of the year
   (Ls 180 to 360) than in the warming half. Read from ``story/data/thermal_dtm_images.csv``
   (``story/thermal_dtm.py``), per site and time of night, sites as the units.
2. Roughness. Cell size follows SWIM's shallow-ice consistency (``docs/CELLSIZE.md``). Does the roughness
   contrast inside against outside (``site/public/data/texture.json``) follow it across sites too? SWIM and
   elevation come from ``story/data/images_env.csv.gz`` at the terrain model's own images.

    python story/ice_checks_dtm.py

Writes ``docs/ICE_CHECKS_DTM.md`` and ``site/public/data/ice_checks_dtm.json``. No downloads.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from brainterrain.design import across_sites, rank_correlation

IMAGES = ROOT / "story" / "data" / "thermal_dtm_images.csv"
TEXTURE = ROOT / "site" / "public" / "data" / "texture.json"
ENV = ROOT / "story" / "data" / "images_env.csv.gz"
OUT_MD = ROOT / "docs" / "ICE_CHECKS_DTM.md"
OUT_JSON = ROOT / "site" / "public" / "data" / "ice_checks_dtm.json"
COOLING = (180.0, 360.0)  # northern autumn and winter; every site is in the north
NIGHT = ("evening", "predawn")
FACTORS = {
    "ci_0_1": "SWIM ice consistency 0 to 1 m",
    "ci_1_5": "SWIM ice consistency 1 to 5 m",
    "ci_5": "SWIM ice consistency below 5 m",
    "elev_m": "MOLA elevation (m)",
}
METRICS = {
    "nu_8m": "Roughness at 8 m, inside / outside",
    "hurst": "Hurst exponent, inside / outside",
}


def season_pairs(images: pd.DataFrame) -> pd.DataFrame:
    """Per site and time of night with images in both halves of the year: the median inside - outside
    difference in each half and the cooling half less the warming half."""
    use = images[
        (images.kind == "brain_coral")
        & images.vetted.astype(bool)
        & ~images.dust_storm.astype(bool)
        & images.period.isin(NIGHT)
        & np.isfinite(images.diff_k)
    ]
    if (use.ls < 0).any() or (use.ls >= 360).any():
        raise ValueError("solar longitude must be within 0 to 360")
    cooling = (use.ls >= COOLING[0]) & (use.ls < COOLING[1])
    rows = []
    for (site, period), g in use.groupby(["site", "period"]):
        cool, warm = g.diff_k[cooling.loc[g.index]], g.diff_k[~cooling.loc[g.index]]
        if len(cool) and len(warm):
            rows.append(
                {
                    "site": site,
                    "period": period,
                    "images_cooling": len(cool),
                    "images_warming": len(warm),
                    "cooling_k": round(float(cool.median()), 3),
                    "warming_k": round(float(warm.median()), 3),
                    "change_k": round(float(cool.median() - warm.median()), 3),
                }
            )
    return pd.DataFrame(rows)


def night_counts(images: pd.DataFrame) -> dict[str, int]:
    use = images[
        (images.kind == "brain_coral")
        & images.vetted.astype(bool)
        & ~images.dust_storm.astype(bool)
        & images.period.isin(NIGHT)
    ]
    return {"images": len(use), "sites": int(use.site.nunique())}


def site_table(texture: dict[str, Any], env: pd.DataFrame) -> pd.DataFrame:
    """Vetted sites: the matched inside / outside ratios and SWIM and elevation at the model's images."""
    rows = []
    for s in texture["sites"]:
        if not s["vetted"]:
            continue
        found = re.match(r"DTE\w\w_(\d{6}_\d{4})_(\d{6}_\d{4})", s["dtm"])
        if not found:
            raise ValueError(f"cannot read the image pair from {s['dtm']}")
        at = env[env.id.str[4:].isin(found.groups())]
        row = {
            "site": s["site"],
            **{m: s["metrics"][m]["ratio"] for m in METRICS},
            "images": len(at),
        }
        row.update(
            {f: round(float(at[f].mean()), 3) if len(at) else None for f in FACTORS}
        )
        rows.append(row)
    return pd.DataFrame(rows)


def correlations(sites: pd.DataFrame) -> list[dict[str, Any]]:
    out = []
    for metric in METRICS:
        for factor in FACTORS:
            r = rank_correlation(sites[factor], sites[metric])
            out.append(
                {
                    "metric": metric,
                    "factor": factor,
                    "rho": round(r["rho"], 3),
                    "p": round(r["p"], 4),
                    "sites": r["n"],
                }
            )
    return out


def _p(v: float | None) -> str:
    return "-" if v is None else f"{v:.3g}"


def write_md(data: dict[str, Any]) -> str:
    s, t = data["season"], data["season"]["across_sites"]
    lines = [
        "# Two checks of buried ice at the terrain-model sites",
        "",
        "Written by `story/ice_checks_dtm.py`; do not edit. Both use tables already in the repository.",
        "",
        "## 1. Night temperature, cooling half of the year against warming half",
        "",
        "Ice within reach of the yearly heat wave makes the ground above it warmer at night in autumn and winter",
        "and colder in spring and summer (Bandfield & Feldman 2008). Shallower ice under brain coral than beside",
        "it would make inside - outside higher in the cooling half (Ls 180 to 360): a positive change below.",
        "Evening and before-dawn images are kept apart, because the two differ by themselves.",
        "",
        (
            f"Of {s['night']['images']} night images at {s['night']['sites']} vetted sites, {t['sites']} sites "
            "have both halves at the same time of night."
        ),
        "",
        "| Site | Time of night | Images, cooling / warming | Inside - outside, cooling (K) | Warming (K) | Change (K) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in s["pairs"]:
        lines.append(
            f"| {r['site']} | {r['period']} | {r['images_cooling']} / {r['images_warming']} | {r['cooling_k']:+.2f} | "
            f"{r['warming_k']:+.2f} | {r['change_k']:+.2f} |"
        )
    lines += [
        "",
        (
            f"Across sites (a site with both times of night counts once, with their mean): {t['above']} of "
            f"{t['sites']} positive, mean {_p(t['mean'])} K, median {_p(t['median'])} K, sign test p "
            f"{_p(t['p_sign'])}, sign-flip p {_p(t['p_sign_flip'])}."
        ),
        "",
        f"**Reading.** {s['reading']}",
        "",
        "## 2. Roughness contrast against shallow ice, across sites",
        "",
        (
            "| Site | Roughness at 8 m, inside / outside | Hurst, inside / outside | SWIM 0 to 1 m | SWIM 1 to 5 m | "
            "SWIM below 5 m | Elevation (m) |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in data["roughness"]["sites"]:
        cells = ["-" if r[f] is None else f"{r[f]:g}" for f in FACTORS]
        lines.append(
            f"| {r['site']} | {r['nu_8m']:.2f} | {r['hurst']:.2f} | "
            + " | ".join(cells)
            + " |"
        )
    lines += [
        "",
        "| Measure | Against | Spearman rho | Permutation p | Sites |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in data["roughness"]["correlations"]:
        lines.append(
            f"| {METRICS[r['metric']]} | {FACTORS[r['factor']]} | {r['rho']:+.2f} | {r['p']:.3f} | {r['sites']} |"
        )
    lines += [
        "",
        f"**Reading.** {data['roughness']['reading']}",
        "",
        "## Not validated",
        "",
        "- The season check has few sites and one to three images per half; it cannot exclude a difference of a",
        "  kelvin or two. Times of night are not matched closer than evening or before dawn, and Mars years are mixed.",
        "- Dust is handled by leaving out the global storms only.",
        "- SWIM's consistency is a regional map (tens of km) read at the image centres, not a depth; sites whose",
        "  images are not among the searched images have no value and are left out. Eight correlations are listed",
        "  and none is corrected for the others.",
        "- Neither check has been compared with a thermal model of these sites.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    for path in (IMAGES, TEXTURE, ENV):
        if not path.exists():
            raise SystemExit(f"missing {path.relative_to(ROOT)}")
    images = pd.read_csv(IMAGES)
    pairs = season_pairs(images)
    test = across_sites(pairs.groupby("site").change_k.mean().to_numpy())
    p = test["p_sign_flip"]
    floor = 2.0 / 2 ** test["sites"] if test["sites"] else 1.0
    season_reading = (
        f"No seasonal change is shown (p {_p(p)}). With {test['sites']} sites the smallest p this test can "
        f"give is {floor:.3g}, so the check is too thin to say whether brain coral sits over shallower ice; it "
        "needs night images of the same sites in both halves of the year."
        if p is None or p >= 0.05
        else f"Inside - outside changes with the half of the year (p {_p(p)}); see the limits below."
    )
    sites = site_table(json.loads(TEXTURE.read_text()), pd.read_csv(ENV))
    corr = correlations(sites)
    best = min(corr, key=lambda r: r["p"])
    rough_reading = (
        f"No measure follows SWIM ice or elevation across these sites (smallest p {best['p']:.3f}, "
        f"{METRICS[best['metric']].split(',')[0].lower()} against {FACTORS[best['factor']]}, rho {best['rho']:+.2f}, "
        f"{best['sites']} sites). Cell size follows shallow ice over 119 images; the roughness contrast over "
        f"{best['sites']} sites does not show it, and with so few sites only a strong relation would."
        if best["p"] >= 0.05
        else f"The strongest relation is {METRICS[best['metric']]} against {FACTORS[best['factor']]} "
        f"(rho {best['rho']:+.2f}, p {best['p']:.3f}, uncorrected, {best['sites']} sites)."
    )
    data = {
        "source": "story/ice_checks_dtm.py",
        "season": {
            "cooling_ls": list(COOLING),
            "night": night_counts(images),
            "pairs": pairs.to_dict("records"),
            "across_sites": test,
            "reading": season_reading,
        },
        "roughness": {
            "sites": json.loads(sites.to_json(orient="records")),
            "correlations": corr,
            "reading": rough_reading,
        },
    }
    OUT_JSON.write_text(json.dumps(data, indent=1) + "\n")
    OUT_MD.write_text(write_md(data))
    print(f"wrote {OUT_MD.relative_to(ROOT)}, {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
