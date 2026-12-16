"""Is there more ground ice at brain coral than around it, or than at rejected images? Radar, neutrons and exposed ice.

Reads ``story/data/ice_by_image.csv.gz`` and ``story/data/ice_exposures_hirise.csv`` (``story/sample_ice.py``),
``story/data/ice_exposures_literature.csv`` (published icy and non-icy new craters, typed from the papers) and the
site's ``results.json``. Writes ``site/public/data/ice.json``, ``docs/ICE.md`` and ``story/figures/fig5_ice.*``.

Each factor is tested with ``brainterrain.contrast.matched_contrast`` (stratified AUC, labels permuted within
strata) for confirmed brain coral (vetted yes) against three controls:

* ``rejected``: images the scientists looked at and rejected, same 2.5° latitude bin (and again with 1°);
* ``band``: searched images with nothing segmented, same latitude bin;
* ``region``: the same, inside the same 10° longitude box.

A factor distinguishes brain coral only if it passes with both bin widths after a Holm correction over the
factors of its control. Regional maps (neutrons, GRS: footprints of ~500 km) give many images the same value, so
each test is repeated with one value per 2° cell and class (``p_cells``); only that version counts for them.

    python story/make_ice.py [--figure]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from brainterrain import data
from brainterrain.contrast import matched_contrast, strata
from brainterrain.ice import nearest_km

DATA = ROOT / "story" / "data"
OUT_JSON = ROOT / "site" / "public" / "data" / "ice.json"
OUT_MD = ROOT / "docs" / "ICE.md"
FIG = ROOT / "story" / "figures"
N_PERM = 4000
ALPHA = 0.05
CELL_DEG = 2.0
BAND_LAT = (30.0, 50.0)

# factor: label, unit, source, footprint, regional (tested on 2-degree cells)
FACTORS: dict[str, tuple[str, str, str, str, bool]] = {
    "n_site": (
        "Neutron ice consistency",
        "",
        "SWIM 2.0 C_N (Pathare et al. 2018, Odyssey NS)",
        "~500 km",
        True,
    ),
    "grs_h2o_2deg": (
        "GRS water, 2° bins",
        "wt % H₂O",
        "Odyssey GRS (Boynton et al. 2007)",
        "~500 km",
        True,
    ),
    "grs_h2o_5deg_smooth": (
        "GRS water, 10° smoothed",
        "wt % H₂O",
        "Odyssey GRS (Boynton et al. 2007)",
        "~600 km",
        True,
    ),
    "rs_site": (
        "SHARAD surface power consistency",
        "",
        "SWIM 2.0 C_RS",
        "~3–10 km",
        False,
    ),
    "rs_minus_ring": (
        "SHARAD surface power consistency, image minus 10–30 km ring",
        "",
        "SWIM 2.0 C_RS",
        "~3–10 km",
        False,
    ),
    "rd_near": (
        "Share of the 10–30 km ring over a SHARAD subsurface reflector",
        "",
        "SWIM 2.0 C_RD coverage",
        "~3–10 km",
        False,
    ),
    "g_ring_cover": (
        "Share of the 10–30 km ring with mapped ice landforms",
        "",
        "SWIM 2.0 C_G coverage",
        "CTX units",
        False,
    ),
    "exposure_nearest_km": (
        "Distance to the nearest HiRISE ice-exposure site (titles; sparse proxy)",
        "km",
        "HiRISE titles",
        "point",
        True,
    ),
}


SHORT = {
    "n_site": "Neutron (SWIM C_N)",
    "grs_h2o_2deg": "GRS H₂O, 2°",
    "grs_h2o_5deg_smooth": "GRS H₂O, smoothed",
    "rs_site": "SHARAD surface power",
    "rs_minus_ring": "SHARAD power, image − ring",
    "rd_near": "SHARAD reflector in ring",
    "g_ring_cover": "Ice landforms in ring",
    "exposure_nearest_km": "Nearest HiRISE ice exposure",
}


def holm(p: list[float]) -> list[float]:
    """Holm–Bonferroni adjusted p-values, in the input order."""
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        adj[j] = run
    return adj.tolist()


def load() -> pd.DataFrame:
    r = data.load_results(ROOT / "site" / "public" / "data")
    ice = pd.read_csv(DATA / "ice_by_image.csv.gz")
    d = r.merge(ice, on="id", how="inner")
    lit = pd.read_csv(DATA / "ice_exposures_literature.csv")
    icy = lit[lit["icy"] == "yes"]
    d["lit_icy_km"], _ = nearest_km(d["lat"], d["lon"], icy["lat"], icy["lon"])
    d["rs_minus_ring"] = d["rs_site"] - d["rs_ring"]
    # a reflector under the ring: its share of the ring (0 where none was mapped)
    d["rd_near"] = d["rd_ring_cover"].fillna(0.0)
    return d


def cell_collapse(
    f: pd.DataFrame, col: str, target: pd.Series
) -> tuple[pd.DataFrame, pd.Series]:
    """One row per 2° cell and class (median value), so a regional map counts each place once."""
    g = f.assign(
        _t=target.to_numpy(),
        _ci=np.floor(f["lat"] / CELL_DEG),
        _cj=np.floor(np.mod(f["lon"], 360) / CELL_DEG),
    )
    agg = g.groupby(["_ci", "_cj", "_t"], as_index=False).agg(
        lat=("lat", "median"), lon=("lon", "median"), value=(col, "median")
    )
    return agg.rename(columns={"value": col}), agg["_t"].astype(bool)


def _test(
    f: pd.DataFrame, col: str, target: pd.Series, lon_bin: float | None, regional: bool
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, lat_bin in (("main", 2.5), ("fine", 1.0)):
        out[name] = matched_contrast(
            f[col], target, strata(f, lat_bin, lon_bin), n_perm=N_PERM, seed=0
        )
    m, fi = out["main"], out["fine"]
    row = {
        "auc": round(m.auc, 3),
        "p": round(m.p, 4),
        "auc_fine": round(fi.auc, 3),
        "p_fine": round(fi.p, 4),
        "median_brain_coral": round(m.median_target, 3),
        "median_control": round(m.median_control, 3),
        "n_brain_coral": m.n_target,
        "n_control": m.n_control,
        "n_strata": m.n_strata,
    }
    if regional:
        cf, ct = cell_collapse(f, col, target)
        try:
            c = matched_contrast(
                cf[col], ct, strata(cf, 2.5, lon_bin), n_perm=N_PERM, seed=0
            )
            row |= {
                "auc_cells": round(c.auc, 3),
                "p_cells": round(c.p, 4),
                "n_cells": c.n_target,
            }
        except ValueError:
            row |= {"auc_cells": None, "p_cells": None, "n_cells": 0}
    return row


def contrasts(d: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    yes = d["status"] == "vetted_yes"
    out: dict[str, list[dict[str, Any]]] = {}
    for control, pool, lon_bin in (
        ("rejected", d["status"] == "vetted_no", None),
        ("band", d["status"] == "searched", None),
        ("region", d["status"] == "searched", 10.0),
    ):
        m = yes | pool
        f = d[m].reset_index(drop=True)
        t = yes[m].reset_index(drop=True)
        rows = []
        for col, (label, unit, src, scale, regional) in FACTORS.items():
            try:
                res = _test(f, col, t, lon_bin, regional)
            except ValueError as err:  # no stratum with both kinds of image
                res = {"error": str(err)}
            rows.append(
                {
                    "factor": col,
                    "label": label,
                    "unit": unit,
                    "source": src,
                    "scale": scale,
                    "regional": regional,
                }
                | res
            )
        ok = [r for r in rows if "p" in r]
        for r, pa, pb in zip(
            ok, holm([r["p"] for r in ok]), holm([r["p_fine"] for r in ok]), strict=True
        ):
            r["p_holm"], r["p_fine_holm"] = round(pa, 4), round(pb, 4)
        reg = [r for r in ok if r["regional"] and r.get("p_cells") is not None]
        for r, pc in zip(reg, holm([r["p_cells"] for r in reg]), strict=True):
            r["p_cells_holm"] = round(pc, 4)
        for r in ok:
            passes = r["p_holm"] < ALPHA and r["p_fine_holm"] < ALPHA
            if r["regional"]:
                passes = passes and r.get("p_cells_holm", 1.0) < ALPHA
            r["distinguishes"] = bool(passes)
        out[control] = rows
    return out


def sign_p(k: int, n: int) -> float:
    """Two-sided exact sign test."""
    from math import comb

    if n == 0:
        return 1.0
    lo = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(lo + 1)) / 2**n)


def inside_vs_ring(d: pd.DataFrame) -> list[dict[str, Any]]:
    """SHARAD surface power at the image against its own ring, per class (30–50° latitude, either hemisphere)."""
    band = d[d["lat"].abs().between(*BAND_LAT)]
    rows = []
    for status, label in (
        ("vetted_yes", "brain coral"),
        ("vetted_no", "rejected"),
        ("searched", "searched, none found"),
    ):
        x = band.loc[band["status"] == status, "rs_minus_ring"].dropna()
        nz = x[x.abs() > 1e-6]
        k = int((nz > 0).sum())
        rows.append(
            {
                "class": label,
                "n": len(x),
                "median": round(float(x.median()), 3) if len(x) else None,
                "higher_than_ring": k,
                "lower_than_ring": int((nz < 0).sum()),
                "p_sign": round(sign_p(k, len(nz)), 4),
            }
        )
    return rows


def exposures(d: pd.DataFrame) -> dict[str, Any]:
    lit = pd.read_csv(DATA / "ice_exposures_literature.csv")
    hi = pd.read_csv(DATA / "ice_exposures_hirise.csv")
    yes = d[d["status"] == "vetted_yes"]
    north = yes[yes["lat"] > 0]["lat"]
    firm_n = hi[(hi["kind"].isin(["impact", "scarp"])) & (hi["lat"] > 0)]
    icy_n = lit[(lit["icy"] == "yes") & (lit["lat"] > 0)]
    return {
        "brain_coral_north_lat": {
            "p5": round(float(north.quantile(0.05)), 2),
            "median": round(float(north.median()), 2),
            "p95": round(float(north.quantile(0.95)), 2),
            "n": len(north),
        },
        "lowest_icy_impact_north_lat": round(float(icy_n["lat"].min()), 2),
        "lowest_icy_impact_north_source": icy_n.loc[icy_n["lat"].idxmin(), "source"],
        "lowest_hirise_title_exposure_north_lat": round(float(firm_n["lat"].min()), 2),
        "hirise_title_sites": hi["kind"].value_counts().to_dict(),
        "brain_coral_within_300km_of_icy_crater": int((yes["lit_icy_km"] <= 300).sum()),
        "brain_coral_n": len(yes),
        "nearest_icy_crater_km_median": round(float(yes["lit_icy_km"].median()), 0),
        "scarps_lat_range": "50–61° N and S (Dundas et al. 2021)",
    }


NOT_VALIDATED = [
    (
        "The complete catalogue of ice-exposing craters and scarps (Dundas et al. 2021, USGS data release "
        "doi:10.5066/P9Y8FR1R) could not be downloaded here (sciencebase.gov is outside this environment's network). "
        "The literature table holds the six lowest-latitude icy craters of Dundas et al. 2014 Table 1, the 35°N crater "
        "of Dundas et al. 2023 and the eleven non-icy new craters of Dundas et al. 2014 Table 3; the HiRISE title list "
        "is a proxy that misses exposures whose titles do not say so."
    ),
    (
        "SWIM values were checked against the SWIM browse images only by eye; the neutron layer is SWIM's rescaling of "
        "Pathare et al. (2018) lower-layer hydrogen (≥25% → 1, <5% → −1), not the hydrogen itself."
    ),
    (
        "Neutron and GRS footprints (~500 km) are wider than the distance between brain coral and its controls in the "
        "same region; they can compare regions, not an image with its surroundings."
    ),
    (
        "SHARAD surface power consistency is a five-level class of the global distribution (SWIM 2.0), not calibrated "
        "power; SHARAD radargrams were not read here."
    ),
]


def write_md(res: dict[str, Any]) -> str:
    lines = [
        "# Ground ice at brain coral: radar, neutrons and exposed ice",
        "",
        (
            "Generated by `story/make_ice.py` from `story/data/ice_by_image.csv.gz` (`story/sample_ice.py`). "
            "Brain coral is the vetted-yes images; each factor is compared within latitude strata (AUC: 0.5 no "
            "difference, above 0.5 higher at brain coral). *Distinguishes* needs Holm-corrected p < 0.05 with 2.5° "
            "and 1° bins, and for regional maps also with one value per 2° cell."
        ),
        "",
    ]
    names = {
        "rejected": "Against rejected images (same latitude)",
        "band": "Against searched images with nothing found (same latitude)",
        "region": "Against searched images in the same 10° longitude box",
    }
    for control, rows in res["contrasts"].items():
        lines += [f"## {names[control]}", ""]
        lines += [
            "| Factor | Footprint | Brain coral / control (median) | n | AUC | p (Holm) | per 2° cell: AUC, p | Distinguishes |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in rows:
            if "p" not in r:
                lines.append(
                    f"| {r['label']} | {r['scale']} | – | – | – | – | – | {r['error']} |"
                )
                continue
            cells = (
                f"{r['auc_cells']}, {r['p_cells']}"
                if r.get("p_cells") is not None
                else "–"
            )
            unit = f" {r['unit']}" if r["unit"] else ""
            lines.append(
                f"| {r['label']} | {r['scale']} | {r['median_brain_coral']} / {r['median_control']}{unit} | "
                f"{r['n_brain_coral']} / {r['n_control']} | {r['auc']} | {r['p_holm']} | {cells} | "
                f"{'yes' if r['distinguishes'] else 'no'} |"
            )
        lines.append("")
    lines += [
        "## SHARAD surface power: the image against its own 10–30 km ring (30–50° latitude)",
        "",
        "| Images | n | Median, image minus ring | Higher / lower than ring | Sign test p |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in res["inside_vs_ring"]:
        lines.append(
            f"| {r['class']} | {r['n']} | {r['median']} | {r['higher_than_ring']} / {r['lower_than_ring']} | {r['p_sign']} |"
        )
    e = res["exposures"]
    b = e["brain_coral_north_lat"]
    lines += [
        "",
        "## Exposed ice and the brain coral band",
        "",
        f"* Brain coral in the north: 5th–95th percentile {b['p5']}–{b['p95']}°N (median {b['median']}°N, n = {b['n']}).",
        (
            f"* Lowest-latitude ice exposed by a new impact: {e['lowest_icy_impact_north_lat']}°N "
            f"({e['lowest_icy_impact_north_source']}). Lowest firm HiRISE-title exposure: "
            f"{e['lowest_hirise_title_exposure_north_lat']}°N."
        ),
        f"* Ice-exposing scarps: {e['scarps_lat_range']}, poleward of every brain coral image.",
        (
            f"* {e['brain_coral_within_300km_of_icy_crater']} of {e['brain_coral_n']} brain coral images lie within 300 km "
            f"of a published icy crater (median distance {e['nearest_icy_crater_km_median']:.0f} km)."
        ),
        "",
        "## See also",
        "",
        "* [ROUGHNESS.md](ROUGHNESS.md): HiRISE terrain-model roughness inside and outside brain coral.",
        "* [FROST.md](FROST.md): which CTX and HiRISE images could show seasonal frost at the same sites.",
        "",
        "## Not validated",
        "",
    ]
    lines += [f"* {x}" for x in res["not_validated"]]
    lines += [
        "",
        "## References",
        "",
        (
            "* Boynton, W. V., et al. (2007), Concentration of H, Si, Cl, K, Fe, and Th in the low- and mid-latitude "
            "regions of Mars, JGR 112, E12S99 (PDS ODY-M-GRS-5-ELEMENTS-V1.0)."
        ),
        (
            "* Dundas, C. M., et al. (2014), HiRISE observations of new impact craters exposing Martian ground ice, "
            "JGR Planets 119, 109–127."
        ),
        (
            "* Dundas, C. M., et al. (2021), Widespread exposures of extensive clean shallow ice in the midlatitudes of "
            "Mars, JGR Planets 126, e2020JE006617."
        ),
        (
            "* Dundas, C. M., et al. (2023), A large new crater exposes the limits of water ice on Mars, GRL 50, "
            "e2022GL100747."
        ),
        (
            "* Morgan, G. A., et al. (2021), Availability of subsurface water-ice resources in the northern "
            "mid-latitudes of Mars, Nature Astronomy 5, 230–236 (SWIM 2.0 products, swim.psi.edu)."
        ),
        (
            "* Pathare, A. V., et al. (2018), Assessing the power law hypothesis for the size–frequency distribution "
            "of terrestrial and martian ground ice, Icarus 301, 97–116."
        ),
        "* Posiolova, L. V., et al. (2022), Largest recent impact craters on Mars, Science 378, 412–417.",
        "",
    ]
    return "\n".join(lines)


def figure(d: pd.DataFrame, res: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, ink, ink2, grid = (
        "#257de0",
        "#f47230",
        "#191919",
        "#666666",
        "#e6e6e6",
    )
    plt.rcParams.update(
        {"font.size": 8, "axes.edgecolor": "#bbbbbb", "savefig.facecolor": "white"}
    )
    fig, ax = plt.subplots(
        1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1, 1.1]}
    )

    a = ax[0]
    north = d[d["lat"] > 20]
    bins = np.arange(20, 62, 1.0)
    yes = north[north["status"] == "vetted_yes"]["lat"]
    no = north[north["status"] == "vetted_no"]["lat"]
    a.hist(yes, bins=bins, color=blue, alpha=0.85, label=f"Brain coral (n={len(yes)})")
    a.hist(
        no,
        bins=bins,
        histtype="step",
        color=ink,
        lw=1.0,
        label=f"Rejected (n={len(no)})",
    )
    lit = pd.read_csv(DATA / "ice_exposures_literature.csv")
    top = a.get_ylim()[1] * 1.02
    a.set_ylim(0, top * 1.12)
    for icy, mk, col, lab in (
        ("yes", "v", orange, "Icy new crater"),
        ("no", "x", ink2, "New crater, no ice seen"),
    ):
        s = lit[(lit["icy"] == icy) & (lit["lat"] > 0)]
        a.scatter(
            s["lat"],
            np.full(len(s), top * 1.05),
            marker=mk,
            color=col,
            s=16,
            label=lab,
            zorder=3,
        )
    a.axvspan(50, 61, color=grid, zorder=0, label="Ice scarps (50–61°)")
    a.set_xlabel("Latitude (°N)")
    a.set_ylabel("Images per 1° bin")
    a.set_xlim(20, 62)
    a.legend(frameon=False, fontsize=6, loc="center left", bbox_to_anchor=(0.0, 0.62))
    a.set_title(
        "a  Brain coral and exposed ice, north", loc="left", fontsize=8.5, color=ink
    )

    a = ax[1]
    rows = []
    for control, col in (("rejected", ink), ("band", blue), ("region", orange)):
        for i, r in enumerate(res["contrasts"][control]):
            if "auc" not in r:
                continue
            auc = (
                r["auc_cells"]
                if r["regional"] and r.get("auc_cells") is not None
                else r["auc"]
            )
            rows.append(
                {
                    "control": control,
                    "factor": r["factor"],
                    "label": r["label"],
                    "auc": auc,
                    "distinguishes": r["distinguishes"],
                }
            )
            off = {"rejected": -0.22, "band": 0.0, "region": 0.22}[control]
            a.scatter(
                auc,
                i + off,
                color=col,
                s=16,
                marker="o",
                facecolors=col if r["distinguishes"] else "white",
                zorder=3,
                label=control if i == 0 else None,
            )
    labels = [SHORT[r["factor"]] for r in res["contrasts"]["rejected"]]
    a.set_yticks(range(len(labels)))
    a.set_yticklabels(labels, fontsize=6)
    a.invert_yaxis()
    a.axvline(0.5, color=ink2, lw=0.8, ls="--")
    a.set_xlim(0, 1)
    a.set_xlabel("AUC, brain coral vs control (filled: distinguishes)")
    a.legend(
        frameon=False,
        fontsize=6,
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
        title="Control",
        title_fontsize=6,
    )
    a.set_title(
        "b  Ice evidence, matched in latitude", loc="left", fontsize=8.5, color=ink
    )
    for x in ax:
        x.spines[["top", "right"]].set_visible(False)
        x.grid(color=grid, lw=0.6)
        x.set_axisbelow(True)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig5_ice.png", dpi=300)
    fig.savefig(FIG / "fig5_ice.pdf")
    pd.DataFrame(rows).to_csv(FIG / "fig5_ice.csv", index=False)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--figure",
        action="store_true",
        help="also write story/figures/fig5_ice.* (needs matplotlib)",
    )
    args = ap.parse_args()
    d = load()
    res = {
        "contrasts": contrasts(d),
        "inside_vs_ring": inside_vs_ring(d),
        "exposures": exposures(d),
        "not_validated": NOT_VALIDATED,
    }
    OUT_JSON.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    OUT_MD.write_text(write_md(res))
    print(f"wrote {OUT_JSON} and {OUT_MD}")
    if args.figure:
        figure(d, res)
        print(f"wrote {FIG / 'fig5_ice.png'}")


if __name__ == "__main__":
    main()
