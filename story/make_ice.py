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
import itertools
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
from brainterrain.ice import (
    equatorward_edge,
    exposure_catalogue,
    great_circle_km,
    ice_depth_bounds,
    icy_share_within,
    nearest_km,
    parse_diameters,
)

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
    "icy_km": (
        "Distance to the nearest ice exposure (icy new crater or scarp)",
        "km",
        "Dundas et al. 2021 data release; Dundas et al. 2023",
        "point",
        True,
    ),
    "icy_share_300km": (
        "Share of new craters within 300 km that expose ice",
        "",
        "Dundas et al. 2021 Table S4",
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
    "icy_km": "Nearest ice exposure",
    "icy_share_300km": "Icy share of new craters, 300 km",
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


SHARE_RADIUS_KM = 300.0


def catalogue() -> pd.DataFrame:
    """Dundas et al. (2021) scarps and new craters, plus the later finds of ``ice_exposures_literature.csv``."""
    d21 = DATA / "dundas2021"
    s1 = pd.read_csv(d21 / "TableS1_final.csv")
    s4 = pd.read_csv(d21 / "TableS4_final.csv")
    return exposure_catalogue(
        s1, s4, pd.read_csv(DATA / "ice_exposures_literature.csv")
    )


def load() -> pd.DataFrame:
    r = data.load_results(ROOT / "site" / "public" / "data")
    ice = pd.read_csv(DATA / "ice_by_image.csv.gz")
    d = r.merge(ice, on="id", how="inner")
    cat = catalogue()
    icy = cat[cat["icy"] == "yes"]
    d["icy_km"], _ = nearest_km(d["lat"], d["lon"], icy["lat"], icy["lon"])
    craters = cat[(cat["kind"] == "impact") & cat["icy"].isin(["yes", "no"])]
    d["icy_share_300km"] = icy_share_within(
        d["lat"],
        d["lon"],
        craters["lat"],
        craters["lon"],
        craters["icy"] == "yes",
        SHARE_RADIUS_KM,
    )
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
    cat = catalogue()
    hi = pd.read_csv(DATA / "ice_exposures_hirise.csv")
    yes = d[d["status"] == "vetted_yes"]
    north = yes[yes["lat"] > 0]["lat"]
    cn = cat[(cat["lat"] > 0) & (cat["kind"] == "impact")]
    icy_n = cn[cn["icy"] == "yes"]
    lo, hi_lat = float(north.quantile(0.05)), float(north.quantile(0.95))
    band = cn[cn["lat"].between(lo, hi_lat)]
    scarps = cat[(cat["kind"] == "scarp") & (cat["icy"] == "yes")]
    near = yes["icy_km"] <= SHARE_RADIUS_KM
    return {
        "brain_coral_north_lat": {
            "p5": round(lo, 2),
            "median": round(float(north.median()), 2),
            "p95": round(hi_lat, 2),
            "n": len(north),
        },
        "lowest_icy_impact_north_lat": round(float(icy_n["lat"].min()), 2),
        "lowest_icy_impact_north_source": icy_n.loc[icy_n["lat"].idxmin(), "source"],
        "lowest_icy_impact_north_2021_release_lat": round(
            float(
                icy_n.loc[
                    icy_n["source"].str.startswith("Dundas et al. 2021"), "lat"
                ].min()
            ),
            2,
        ),
        "lowest_nonicy_impact_north_lat": round(
            float(cn.loc[cn["icy"] == "no", "lat"].min()), 2
        ),
        "new_craters_in_band": {
            k: int(v) for k, v in band["icy"].value_counts().items()
        },
        "catalogue_counts": {
            f"{k}_{i}": int(v)
            for (k, i), v in cat.groupby(["kind", "icy"]).size().items()
        },
        "scarps_abs_lat": [
            round(float(scarps["lat"].abs().min()), 1),
            round(float(scarps["lat"].abs().max()), 1),
        ],
        "brain_coral_within_300km_of_ice_exposure": int(near.sum()),
        "brain_coral_n": len(yes),
        "nearest_ice_exposure_km_median": round(float(yes["icy_km"].median()), 0),
        "hirise_title_sites": hi["kind"].value_counts().to_dict(),
    }


NOT_VALIDATED = [
    (
        "Depth to ice from crater size assumes a crater reaches 0.1 of its diameter (0.2 as the generous case); "
        "real excavation depths of 1–50 m new craters were not measured here, and an ice-free crater can hide "
        "pore ice that does not show as bright material (Dundas et al. 2014 Table 3)."
    ),
    (
        (
            "The exposure catalogue is the Dundas et al. (2021) data release (new craters poleward of 35° and scarps found "
            "up to 2020) plus the 35°N crater of 2021; craters found since are not in it. New craters are found where "
            "CTX happened to look twice, so a region with no catalogued crater is unsampled, not ice-free."
        ),
        (
            "SWIM values were checked against the SWIM browse images only by eye; the neutron layer is SWIM's rescaling of "
            "Pathare et al. (2018) lower-layer hydrogen (≥25% → 1, <5% → −1), not the hydrogen itself."
        ),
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
            f"({e['lowest_icy_impact_north_source']}); in the 2021 release "
            f"{e['lowest_icy_impact_north_2021_release_lat']}°N. Non-icy new craters reach down to "
            f"{e['lowest_nonicy_impact_north_lat']}°N (the release starts at 35°)."
        ),
        (
            f"* New craters inside the brain coral band ({b['p5']}–{b['p95']}°N): "
            f"{e['new_craters_in_band'].get('yes', 0)} icy, {e['new_craters_in_band'].get('possible', 0)} possibly "
            f"icy, {e['new_craters_in_band'].get('no', 0)} without visible ice."
        ),
        (
            f"* Confirmed ice scarps: {e['scarps_abs_lat'][0]}–{e['scarps_abs_lat'][1]}° N and S "
            "(Dundas et al. 2021), poleward of every brain coral image."
        ),
        (
            f"* {e['brain_coral_within_300km_of_ice_exposure']} of {e['brain_coral_n']} brain coral images lie "
            f"within 300 km of an ice exposure (median distance {e['nearest_ice_exposure_km_median']:.0f} km)."
        ),
        (
            f"* Catalogue: {e['catalogue_counts']['impact_yes']} icy, {e['catalogue_counts']['impact_possible']} "
            f"possible and {e['catalogue_counts']['impact_no']} non-icy new craters; {e['catalogue_counts']['scarp_yes']} "
            f"confirmed and {e['catalogue_counts']['scarp_possible']} candidate scarps. HiRISE titles alone name "
            f"{sum(e['hirise_title_sites'].values())} exposure sites (`ice_exposures_hirise.csv`, a cross-check)."
        ),
        "",
        "## Depth to ice from new craters (Dundas et al. 2021 Table S4, 30–50°)",
        "",
        (
            "A small new crater reaches about a tenth of its diameter (0.1; 0.2 as the generous case). The smallest "
            "icy crater of a site caps the depth to ice; the largest ice-free crater smaller than it sets a floor. "
            f"The THEMIS night-temperature work allows ice no shallower than {THEMIS_MIN_ICE_M} m at the confirmed sites."
        ),
        "",
        "| Site | Lat, lon | Ice? | Icy / ice-free craters (m) | Ice depth (m), d/D 0.1 | Cap at d/D 0.2 | Nearest brain coral (km) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in res["crater_depths"]:
        if c["icy"] != "Yes" and c["nearest_brain_coral_km"] > AT_SITE_KM:
            continue
        lo, hi = c["ice_depth_min_m_0.1"], c["ice_depth_max_m_0.1"]
        rng = f"{lo if lo is not None else '–'} to {hi if hi is not None else '–'}"
        lines.append(
            f"| {c['site']} | {c['lat']:.2f}, {c['lon']:.2f} | {c['icy']} | "
            f"{';'.join(f'{x:g}' for x in c['d_icy_m']) or '–'} / {';'.join(f'{x:g}' for x in c['d_nonicy_m']) or '–'} | "
            f"{rng} | {c['ice_depth_max_m_0.2'] if c['ice_depth_max_m_0.2'] is not None else '–'} | "
            f"{c['nearest_brain_coral_km']} ({c['nearest_brain_coral']}) |"
        )
    at = [c for c in res["crater_depths"] if c["nearest_brain_coral_km"] <= AT_SITE_KM]
    floors = [
        c["ice_depth_min_m_0.1"]
        for c in res["crater_depths"]
        if c["ice_depth_min_m_0.1"] is not None and c["icy"] == "Yes"
    ]
    lines += [
        "",
        f"* {sum(c['icy'] == 'Yes' for c in at)} icy and {sum(c['icy'] == 'No' for c in at)} ice-free new craters lie "
        f"within {AT_SITE_KM:g} km of a brain coral image: "
        + ", ".join(
            f"{c['site']} ({c['icy'].lower()}, {c['nearest_brain_coral']})" for c in at
        )
        + ".",
        (
            f"* Where an icy site also has a smaller ice-free crater, the ice lies {min(floors):g}–{max(floors):g} m down "
            f"(d/D 0.1): none of the craters asks for ice shallower than {THEMIS_MIN_ICE_M} m."
        ),
        "",
        "## The band's edge against the climate model's ice edge",
        "",
    ]
    m = res["model_edges"]
    r = m["obliquity_reaching_band_edge"]
    t = m["edge_today"]
    lines += [
        (
            f"Mars-Liquid-Water-Climatology's grid (thermal inertia {m['surface']['inertia']:g}, albedo "
            f"{m['surface']['albedo']:g}): the latitude where the equilibrium ice table stops being within a given depth, "
            f"walking south from the pole. Brain coral's northern edge (5th percentile) is {m['brain_coral_edge_north_lat']}°N."
        ),
        "",
        (
            f"* Today's obliquity (25.2°): ice within 1 m stops at {t['edge_N_1m_ls251']:g}°N "
            f"({t['edge_N_1m_at_elev_ls251']:g}°N at {m['model_elevation_m']:g} m, brain coral's median elevation being "
            f"{m['brain_coral_median_elevation_m']:g} m)."
        ),
        (
            f"* The 1 m edge reaches {m['brain_coral_edge_north_lat']}°N at obliquity {r['edge_N_1m_ls251']}° "
            f"(perihelion Ls 251) or {r['edge_N_1m_ls71']}° (Ls 71); {r['edge_N_1m_at_elev_ls251']}° at brain coral's "
            "elevation; the 0.5 m edge "
            + (f"at {r['edge_N_0.5m_ls251']}°." if r["edge_N_0.5m_ls251"] is not None else "at no obliquity up to 45°.")
        ),
        (
            f"* Mean obliquity of the model's history: {m['mean_obliquity']['4_to_20myr']}° from 20 to 4 Ma, "
            f"{m['mean_obliquity']['last_4myr']}° since."
        ),
        (
            f"* Caution: today the model keeps ice within 1 m only poleward of {t['edge_N_1m_ls251']:g}°N, while new "
            f"craters expose ice today down to {res['exposures']['lowest_icy_impact_north_lat']}°N. The model's edges sit "
            "too far poleward (Dundas et al. 2014 needed about twice today's water vapour to keep that ice), so the "
            "obliquities above are upper limits: a wetter atmosphere brings the edge to the band at lower obliquity."
        ),
        "",
        "| Obliquity | Ice ≤ 0.5 m, edge °N | ≤ 1 m | ≤ 5 m | ≤ 1 m at brain coral elevation | South, ≤ 1 m |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in m["rows"]:
        if row["ls_perihelion"] != 251.0:
            continue
        lines.append(
            f"| {row['obliquity']:g} | {row['edge_N_0.5m']} | {row['edge_N_1m']} | {row['edge_N_5m']} | "
            f"{row['edge_N_1m_at_elev']} | {row['edge_S_1m']} |"
        )
    lines += [
        "",
        "Perihelion at Ls 251 (as today); `ice.json` holds Ls 71 too.",
    ]
    c = res.get("calibrated_edges")
    if c:
        lines += [
            "",
            "### With the inertia fitted to THEMIS nights",
            "",
            (
                "The model runs about 10 K warm at night against THEMIS with the mosaic's inertia; matching the nights "
                "needs about 0.63 of it (climate repository docs/SITES.md, audit of the THEMIS comparison). "
                f"`story/run_edge_grid.py` reruns the grid at the fitted median beside the nominal surface (climate "
                f"commit {c['climate_commit']})."
            ),
            "",
            "| Surface (inertia) | Today, 1 m edge °N (Ls 251 / 71) | Obliquity at the band edge, 1 m (Ls 251 / 71) | Same, 0.5 m |",
            "| --- | --- | --- | --- |",
        ]

        def deg(v: float | None) -> str:
            # None: the edge never reaches the band within the grid's obliquities.
            return f"{v}°" if v is not None else f"> {c['max_obliquity']:g}°"

        for name, sd in c["surfaces"].items():
            lines.append(
                f"| {name} ({sd['inertia']:g}) | {sd['today_1m_ls251']:g} / {sd['today_1m_ls71']:g} | "
                f"{deg(sd['obliquity_1m_ls251'])} / {deg(sd['obliquity_1m_ls71'])} | "
                f"{deg(sd['obliquity_0.5m_ls251'])} / {deg(sd['obliquity_0.5m_ls71'])} |"
            )
        lines += [
            "",
            (
                "Today's observed ice (new craters to 39°N, 35°N since 2021) is still equatorward of the fitted "
                "surface's edge, so the fitted obliquities remain upper limits."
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
            "* Dundas, C. M., et al. (2021), Locations and properties of ice-exposing scarps and new impact "
            "craters in the mid-latitudes of Mars, USGS data release, doi:10.5066/P9Y8FR1R."
        ),
        (
            "* Dundas, C. M., et al. (2021), Widespread exposures of extensive clean shallow ice in the "
            "midlatitudes of Mars, JGR Planets 126, e2020JE006617."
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
    cat = catalogue()
    top = a.get_ylim()[1] * 1.02
    a.set_ylim(0, top * 1.12)
    rows_y = {"icy": top * 1.08, "no": top * 1.02}
    for kind, icy, mk, col, lab, y in (
        ("impact", "yes", "v", orange, "Icy new crater", rows_y["icy"]),
        ("scarp", "yes", "s", orange, "Ice scarp", rows_y["icy"]),
        ("impact", "no", "x", ink2, "New crater, no ice", rows_y["no"]),
    ):
        s = cat[
            (cat["kind"] == kind) & (cat["icy"] == icy) & (cat["lat"].between(20, 62))
        ]
        a.scatter(
            s["lat"],
            np.full(len(s), y),
            marker=mk,
            color=col,
            s=12,
            lw=0.8,
            label=lab,
            zorder=3,
        )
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


DEPTH_RATIOS = (
    0.1,
    0.2,
)  # excavation depth over diameter of small new craters, low and high
THEMIS_MIN_ICE_M = 0.15  # ice no shallower than this at the confirmed sites (THEMIS night temperatures thread)
EDGE_DEPTHS_M = (0.5, 1.0, 5.0)
AT_SITE_KM = 5.0


def crater_depths(d: pd.DataFrame) -> list[dict[str, Any]]:
    """Depth to ice bracketed by each Table S4 site at 30–50° latitude, with the nearest brain coral image."""
    s4 = pd.read_csv(DATA / "dundas2021" / "TableS4_final.csv")
    s4 = s4[s4["Latitude"].abs().between(*BAND_LAT)]
    yes = d[d["status"] == "vetted_yes"]
    rows = []
    for r in s4.itertuples(index=False):
        icy, dry = parse_diameters(r.D_icy), parse_diameters(r.D_nonicy)
        dist = great_circle_km(
            r.Latitude, r.Longitude, yes["lat"].to_numpy(), yes["lon"].to_numpy()
        )
        k = int(np.argmin(dist))
        row: dict[str, Any] = {
            "site": r[0],
            "lat": float(r.Latitude),
            "lon": float(np.mod(r.Longitude, 360)),
            "icy": r[3],
            "d_icy_m": icy,
            "d_nonicy_m": dry,
            "nearest_brain_coral": yes["id"].iloc[k],
            "nearest_brain_coral_km": round(float(dist[k]), 1),
        }
        for ratio in DEPTH_RATIOS:
            lo, hi = ice_depth_bounds(icy, dry, ratio)
            row[f"ice_depth_min_m_{ratio:g}"] = None if np.isnan(lo) else round(lo, 2)
            row[f"ice_depth_max_m_{ratio:g}"] = None if np.isnan(hi) else round(hi, 2)
        rows.append(row)
    return rows


def model_edges(climate: Path, d: pd.DataFrame) -> dict[str, Any]:
    """Equatorward edge of ground ice in the climate model's grid against obliquity, beside the brain coral band."""
    g = np.load(climate / "data" / "results" / "freeze_thaw_grid.npz")
    e = np.load(climate / "data" / "results" / "ice_table_elevation.npz")
    yes = d[d["status"] == "vetted_yes"]
    elev = float(
        pd.read_csv(DATA / "images_env.csv.gz")
        .set_index("id")
        .loc[yes["id"], "elev_m"]
        .median()
    )
    ke = int(np.argmin(np.abs(e["elevation"] - elev)))
    rows = []
    for ip, per in enumerate(g["ls_perihelion"]):
        for io, obl in enumerate(g["obliquity"]):
            row: dict[str, Any] = {"ls_perihelion": float(per), "obliquity": float(obl)}
            for depth in EDGE_DEPTHS_M:
                for hemi, north in (("N", True), ("S", False)):
                    v = equatorward_edge(g["lat"], g["z_ice"][ip, io], depth, north)
                    row[f"edge_{hemi}_{depth:g}m"] = None if np.isnan(v) else v
                v = equatorward_edge(e["lat"], e["z_ice"][ip, io, ke], depth, True)
                row[f"edge_N_{depth:g}m_at_elev"] = None if np.isnan(v) else v
            rows.append(row)
    north = yes[yes["lat"] > 0]["lat"]
    edge = float(north.quantile(0.05))

    def obliquity_at(key: str, per: float) -> float | None:
        """Obliquity where the edge crosses the band's edge, linear between grid obliquities."""
        pts = [
            (r["obliquity"], r[key])
            for r in rows
            if r["ls_perihelion"] == per and r[key] is not None
        ]
        for (o0, e0), (o1, e1) in itertools.pairwise(pts):
            if e0 > edge >= e1:
                return round(o0 + (o1 - o0) * (e0 - edge) / (e0 - e1), 1)
        return None

    reach = {
        f"{key}_ls{per:g}": obliquity_at(key, per)
        for per in g["ls_perihelion"]
        for key in ("edge_N_0.5m", "edge_N_1m", "edge_N_1m_at_elev", "edge_N_5m")
    }
    today = {
        f"{key}_ls{per:g}": next(
            r[key]
            for r in rows
            if r["ls_perihelion"] == per and abs(r["obliquity"] - 25.19) < 0.01
        )
        for per in g["ls_perihelion"]
        for key in ("edge_N_1m", "edge_N_1m_at_elev")
    }
    s = json.loads((ROOT / "site" / "public" / "data" / "story.json").read_text())
    t = pd.DataFrame(
        {"t_kyr": s["timeline"]["t_kyr"], "obliquity": s["timeline"]["obliquity"]}
    )
    windows = {
        "last_4myr": round(float(t.loc[t["t_kyr"] >= -4000, "obliquity"].mean()), 1),
        "4_to_20myr": round(float(t.loc[t["t_kyr"] < -4000, "obliquity"].mean()), 1),
    }
    return {
        "brain_coral_edge_north_lat": round(edge, 2),
        "model_elevation_m": float(e["elevation"][ke]),
        "brain_coral_median_elevation_m": round(elev, 0),
        "surface": {
            "inertia": float(g["surface_inertia"][0]),
            "albedo": float(g["surface_albedo"][0]),
        },
        "rows": rows,
        "obliquity_reaching_band_edge": reach,
        "edge_today": today,
        "mean_obliquity": windows,
    }


def calibrated_edges(edge: float) -> dict[str, Any] | None:
    """Band-edge obliquity from ``story/data/ice_edge_grid.npz`` (``story/run_edge_grid.py``), per surface."""
    path = DATA / "ice_edge_grid.npz"
    if not path.exists():
        return None
    with np.load(path) as g:
        lat, z = g["lat"], g["z_ice"]
        obl, per = g["obliquity"], g["ls_perihelion"]
        names, inertia = [str(x) for x in g["surfaces"]], g["surface_inertia"]
        commit = str(g["climate_commit"])
    out: dict[str, Any] = {
        "climate_commit": commit[:7],
        "max_obliquity": float(obl.max()),
        "surfaces": {},
    }
    for k, name in enumerate(names):
        sd: dict[str, Any] = {"inertia": float(inertia[k])}
        for ip, lp in enumerate(per):
            for depth in (0.5, 1.0):
                edges = [
                    equatorward_edge(lat, z[ip, io, k], depth, True)
                    for io in range(len(obl))
                ]
                cross = None
                for (o0, e0), (o1, e1) in itertools.pairwise(
                    zip(obl, edges, strict=True)
                ):
                    if e0 > edge >= e1:
                        cross = round(
                            float(o0 + (o1 - o0) * (e0 - edge) / (e0 - e1)), 1
                        )
                        break
                sd[f"today_{depth:g}m_ls{lp:g}"] = edges[
                    int(np.argmin(np.abs(obl - 25.19)))
                ]
                sd[f"obliquity_{depth:g}m_ls{lp:g}"] = cross
        out["surfaces"][name] = sd
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--figure",
        action="store_true",
        help="also write story/figures/fig5_ice.* (needs matplotlib)",
    )
    ap.add_argument(
        "--climate",
        type=Path,
        default=ROOT.parent / "Mars-Liquid-Water-Climatology",
        help="checkout of Mars-Liquid-Water-Climatology (its data/results grids)",
    )
    args = ap.parse_args()
    if not (args.climate / "data" / "results" / "freeze_thaw_grid.npz").exists():
        raise SystemExit(
            f"{args.climate} has no data/results/freeze_thaw_grid.npz: pass --climate"
        )
    d = load()
    res = {
        "contrasts": contrasts(d),
        "inside_vs_ring": inside_vs_ring(d),
        "exposures": exposures(d),
        "crater_depths": crater_depths(d),
        "model_edges": model_edges(args.climate, d),
        "calibrated_edges": calibrated_edges(
            float(
                d.loc[(d["status"] == "vetted_yes") & (d["lat"] > 0), "lat"].quantile(
                    0.05
                )
            )
        ),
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
