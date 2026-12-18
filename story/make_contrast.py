"""What sets brain coral apart: each factor at confirmed brain coral against matched control ground.

Writes site/public/data/contrast.json. Controls:
  band       HiRISE images at the same latitude (2.5 deg bins, each hemisphere) where the classifier found nothing
  region     the same, inside the same 10 deg longitude box (the surrounding region)
  rejected   images the scientists looked at and rejected, same latitude bins (thermal inertia: the only sites sampled)
Each test is repeated with 1 deg latitude bins; a factor counts as distinguishing only if it passes with both
bin widths after a Holm correction over all tests of its control.

    python story/make_contrast.py [--data site/public/data] [--thermal path/to/vetted_sites_thermal_inertia.csv]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from brainterrain import data
from brainterrain.contrast import matched_contrast, scene_test, sign_flip_p, strata

N_PERM = 4000
ALPHA = 0.05
ENV_FACTORS = {
    "elev_m": ("Elevation", "m", "MOLA, image centre", "about a kilometre"),
    "slope_deg_2km": ("Regional slope", "°", "MOLA", "about 2 km"),
    "ci_0_1": (
        "SWIM ice consistency, top 1 m",
        "",
        "SWIM (Morgan et al. 2021)",
        "tens of km",
    ),
    "ci_1_5": (
        "SWIM ice consistency, 1–5 m",
        "",
        "SWIM (Morgan et al. 2021)",
        "tens of km",
    ),
    "ci_5": (
        "SWIM ice consistency, below 5 m",
        "",
        "SWIM (Morgan et al. 2021)",
        "tens of km",
    ),
}
THERMAL_FACTORS = {
    "albedo": ("Albedo", "", "TES (Christensen et al. 2001)", "7 km"),
    "tes_ti_night": (
        "Thermal inertia, TES night",
        "J m⁻² K⁻¹ s⁻½",
        "Putzig & Mellon 2007",
        "3 km",
    ),
    "tes_ti_day": (
        "Thermal inertia, TES day",
        "J m⁻² K⁻¹ s⁻½",
        "Putzig & Mellon 2007",
        "3 km",
    ),
    "themis_ti_centre5km": (
        "Thermal inertia, THEMIS",
        "J m⁻² K⁻¹ s⁻½",
        "THEMIS 100 m mosaic, median within 2.5 km",
        "100 m",
    ),
    "themis_ring": (
        "THEMIS inertia, site minus its 5–9 km ring",
        "J m⁻² K⁻¹ s⁻½",
        "THEMIS 100 m mosaic",
        "100 m",
    ),
}


ROCK_FACTORS = {
    "rock_density_per_km2": ("Rocks per km² (≥ 0.75 m)", "per km²"),
    "rock_density_0.75_1m_per_km2": (
        "Rocks 0.75–1 m per km² (below completeness)",
        "per km²",
    ),
    "rock_density_2_4m_per_km2": ("Rocks 2–4 m per km²", "per km²"),
    "share_above_local_surface": ("Share of rocks above the local surface", ""),
    "trough_over_ridge_rocks": ("Rocks in troughs per rock on ridges", ""),
    "share_on_flat_100m": ("Share of rocks on ground under 5° (100 m)", ""),
    "shadow_aspect": ("Rock shadow height over width", ""),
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


def _test(
    frame: pd.DataFrame, col: str, target: pd.Series, lon_bin: float | None
) -> dict:
    out = {}
    for name, lat_bin in (("main", 2.5), ("fine", 1.0)):
        c = matched_contrast(
            frame[col], target, strata(frame, lat_bin, lon_bin), n_perm=N_PERM, seed=0
        )
        out[name] = c
    m, f = out["main"], out["fine"]
    return {
        "auc": round(m.auc, 3),
        "p": round(m.p, 4),
        "p_fine": round(f.p, 4),
        "auc_fine": round(f.auc, 3),
        "median_brain_coral": round(m.median_target, 3),
        "median_control": round(m.median_control, 3),
        "n_brain_coral": m.n_target,
        "n_control": m.n_control,
        "n_strata": m.n_strata,
    }


def _finish(rows: list[dict]) -> list[dict]:
    a = holm([r["p"] for r in rows])
    b = holm([r["p_fine"] for r in rows])
    for r, pa, pb in zip(rows, a, b, strict=True):
        r["p_holm"] = round(pa, 4)
        r["p_fine_holm"] = round(pb, 4)
        r["distinguishes"] = bool(pa < ALPHA and pb < ALPHA)
    return rows


def env_contrasts(source: Path) -> dict[str, list[dict]]:
    d = pd.concat([data.load_results(source), data.load_env(source)], axis=1)
    yes = d["status"] == "vetted_yes"
    out: dict[str, list[dict]] = {}
    for control, pool, lon_bin in (
        ("band", d["status"] == "searched", None),
        ("region", d["status"] == "searched", 10.0),
        ("rejected", d["status"] == "vetted_no", None),
    ):
        m = yes | pool
        f = d[m]
        rows = []
        for col, (label, unit, src, scale) in ENV_FACTORS.items():
            rows.append(
                {
                    "factor": col,
                    "label": label,
                    "unit": unit,
                    "source": src,
                    "scale": scale,
                }
                | _test(f, col, yes[m], lon_bin)
            )
        out[control] = _finish(rows)
    return out


def thermal_contrasts(path: Path) -> list[dict]:
    t = pd.read_csv(path)
    bad = set(t["vetting"]) - {"yes", "no", "maybe"}
    if bad:
        raise ValueError(f"{path}: unexpected vetting values {sorted(bad)}")
    t["themis_ring"] = t["themis_ti_centre5km"] - t["themis_ti_annulus_5_9km"]
    d = t[t["vetting"].isin(["yes", "no"])].reset_index(drop=True)
    yes = d["vetting"] == "yes"
    rows = [
        {"factor": col, "label": label, "unit": unit, "source": src, "scale": scale}
        | _test(d, col, yes, None)
        for col, (label, unit, src, scale) in THERMAL_FACTORS.items()
    ]
    return _finish(rows)


# Stereo pairs share one DTM and one site: they count once (rock classifier thread, 2026-12-16).
SAME_SITE = {"ESP_035928": "ESP_035862", "ESP_055146": "ESP_046707"}


def by_site(d: pd.DataFrame) -> pd.DataFrame:
    """One row per site and factor: the scenes of a stereo pair averaged."""
    d = d.copy()
    scene = d["scene"].str.slice(0, 10)
    d["site"] = scene.map(lambda x: SAME_SITE.get(x, x))
    cols = ["inside", "outside", "random", "random_lo", "random_hi"]
    return d.groupby(["site", "factor"], as_index=False)[cols].mean()


def rock_contrasts(path: Path, control: int = 0) -> list[dict]:
    """Per site: brain coral against random patches of the same scene (frost heave thread, rock_patches.py).

    ``control=1`` runs the same test on scenes without brain coral, a stand-in mask placed at random: the null.
    """
    d = pd.read_csv(path)
    if "control" in d.columns:
        d = d[d["control"] == control]
    elif control:
        return []
    missing = {
        "scene",
        "factor",
        "inside",
        "outside",
        "random",
        "random_lo",
        "random_hi",
    } - set(d.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    d = by_site(d)
    rows = []
    for col, (label, unit) in ROCK_FACTORS.items():
        g = d[d["factor"] == col]
        if g.empty:
            continue
        t = scene_test(g["inside"], g["random"], g["random_lo"], g["random_hi"])
        rows.append(
            {
                "factor": col,
                "label": label,
                "unit": unit,
                "median_brain_coral": round(float(g["inside"].median()), 4),
                "median_outside": round(float(g["outside"].median()), 4),
                "median_random": round(float(g["random"].median()), 4),
                "median_ratio_to_random": round(
                    float((g["inside"] / g["random"]).median()), 3
                ),
                "scenes": t.n,
                "below": t.below,
                "above": t.above,
                "higher": t.higher,
                "p_outside": round(t.p_outside, 6),
                "p": round(t.p_sign, 6),
            }
        )
    for r, ph in zip(rows, holm([r["p"] for r in rows]), strict=True):
        r["p_holm"] = round(ph, 6)
        # consistent across scenes (sign test) and outside the random range in most of them
        most = max(r["below"], r["above"]) > r["scenes"] / 2
        r["distinguishes"] = bool(ph < ALPHA and most)
        # "likely": consistent before the correction for seven factors, and outside the random range in most scenes
        r["verdict"] = (
            "yes"
            if r["distinguishes"]
            else "likely"
            if (r["p"] < ALPHA and most)
            else "no"
        )
    return rows


def _sign_p(lower: int, higher: int) -> float:
    n = lower + higher
    if n == 0:
        return 1.0
    k = max(lower, higher)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2**n)


def thermal_local(path: Path) -> dict:
    """THEMIS inertia under the classifier's brain coral tiles against the rest of the same image (thermal thread)."""
    d = pd.read_csv(path)
    t = (
        d[d["factor"] == "themis_ti"]
        .dropna(subset=["inside", "around"])
        .reset_index(drop=True)
    )
    if t.empty:
        raise ValueError(f"{path}: no themis_ti rows")
    t["diff"] = t["inside"] - t["around"]
    t["diff_random"] = t["random"] - t["around"]
    groups = {}
    for v in ("yes", "no"):
        g = t[t["vetting"] == v]
        lower, higher = int((g["diff"] < 0).sum()), int((g["diff"] > 0).sum())
        groups[v] = {
            "n": len(g),
            "median_inside_minus_around": round(float(g["diff"].median()), 1),
            "median_random_minus_around": round(float(g["diff_random"].median()), 1),
            "median_relative": round(float((g["diff"] / g["around"]).median()), 4),
            "share_lower": round(lower / max(1, lower + higher), 3),
            "p_sign": _sign_p(lower, higher),
        }
        if {"random_lo", "random_hi"} <= set(g.columns):
            st = scene_test(g["inside"], g["random"], g["random_lo"], g["random_hi"])
            groups[v] |= {
                "below_range": st.below,
                "above_range": st.above,
                "p_outside": st.p_outside,
            }
    m = t[t["vetting"].isin(["yes", "no"])].reset_index(drop=True)
    c = matched_contrast(
        m["diff"], m["vetting"] == "yes", strata(m, 2.5), n_perm=N_PERM, seed=0
    )
    return {
        "source": "thermal thread, Mars-Liquid-Water-Climatology PR 3 (983918e), scripts/export_site_contrast.py",
        "inside": "mean THEMIS 100 m inertia under the classifier's brain coral tiles",
        "around": "the rest of the same image",
        "confirmed": groups["yes"],
        "rejected": groups["no"],
        "confirmed_vs_rejected": {
            "auc": round(c.auc, 3),
            "p": round(c.p, 4),
            "n": [c.n_target, c.n_control],
        },
    }


def thermal_night(path: Path) -> dict | None:
    """THEMIS night brightness temperature, brain coral minus the rest of the image, median over a site's images (K)."""
    d = pd.read_csv(path)
    t = (
        d[d["factor"] == "themis_night_dt"]
        .dropna(subset=["inside"])
        .reset_index(drop=True)
    )
    if t.empty:
        return None
    groups = {}
    for v in ("yes", "no"):
        rows = t[t["vetting"] == v]
        g = rows["inside"]
        colder, warmer = int((g < 0).sum()), int((g > 0).sum())
        groups[v] = {
            "n": len(g),
            "median_k": round(float(g.median()), 2),
            "share_colder": round(colder / max(1, colder + warmer), 3),
            "p_sign": _sign_p(colder, warmer),
        }
        if {"random", "random_lo", "random_hi"} <= set(rows.columns) and rows[
            "random"
        ].notna().any():
            r = rows.dropna(subset=["random", "random_lo", "random_hi"])
            st = scene_test(r["inside"], r["random"], r["random_lo"], r["random_hi"])
            groups[v] |= {
                "median_random_k": round(float(r["random"].median()), 2),
                "median_minus_random_k": round(
                    float((r["inside"] - r["random"]).median()), 2
                ),
                "below_range": st.below,
                "n_with_random": st.n,
            }
    m = t[t["vetting"].isin(["yes", "no"])].reset_index(drop=True)
    c = matched_contrast(
        m["inside"], m["vetting"] == "yes", strata(m, 2.5), n_perm=N_PERM, seed=0
    )
    return {
        "source": "thermal thread, Mars-Liquid-Water-Climatology PR 3 (cf362df), docs/SITES.md",
        "confirmed": groups["yes"],
        "rejected": groups["no"],
        "confirmed_vs_rejected": {
            "auc": round(c.auc, 3),
            "p": round(c.p, 4),
            "n": [c.n_target, c.n_control],
        },
    }


SITE_NAMES = {
    "035651": "Amazonis (flagged, not vetted)",
    "036884": "Mamers Valles",
    "061075": "Arcadia",
}


def rocks_matched(folder: Path) -> dict:
    """Rock density inside brain coral over outside, matched on slope, per site (rock classifier thread)."""
    m = pd.read_csv(folder / "matched_ratios.csv")
    meta = json.loads((folder / "region_metrics.json").read_text())
    regions = pd.read_csv(folder / "region_metrics.csv")
    out: dict = {
        "source": "rock classifier thread, Mars-Rock-Detector survey; files in story/data/rock_survey"
    }
    for size in ("1.0", "2.0"):
        g = m[
            (m["level"] == "site") & (m["comparison"] == f"vs_outside_ge_{size}m")
        ].reset_index(drop=True)
        if g.empty:
            raise ValueError(f"no site rows for rocks >= {size} m")
        logr = np.log(g["ratio"].to_numpy(float))
        below, above = int((logr < 0).sum()), int((logr > 0).sum())
        null = meta["null"]["pooled"]["strip"][f"ge_{size}m"]
        sites = []
        for _, r in g.iterrows():
            key = next((k for k in SITE_NAMES if k in r["site"]), None)
            scenes = sorted(k for k, v in meta["sites"].items() if v == r["site"])
            sites.append(
                {
                    "site": r["site"],
                    "scene": scenes[0] if scenes else r["site"],
                    "name": SITE_NAMES.get(key, "") if key else "",
                    "ratio": round(float(r["ratio"]), 3),
                    "ci": [round(float(r["ci_low"]), 3), round(float(r["ci_high"]), 3)],
                }
            )
        vetted = np.array(
            ["035651" not in x for x in g["site"]]
        )  # Amazonis: flagged, not vetted
        lv = logr[vetted]
        out[f"ge_{size}m_vetted_only"] = {
            "geo_mean": round(float(np.exp(lv.mean())), 3),
            "below": int((lv < 0).sum()),
            "above": int((lv > 0).sum()),
            "p_sign": _sign_p(int((lv < 0).sum()), int((lv > 0).sum())),
            "p_flip": sign_flip_p(lv),
        }
        out[f"ge_{size}m"] = {
            "geo_mean": round(float(np.exp(logr.mean())), 3),
            "below": below,
            "above": above,
            "p_sign": _sign_p(below, above),
            "p_flip": sign_flip_p(logr),
            "null_geo_mean_range": [
                round(null["geo_mean_p2.5"], 3),
                round(null["geo_mean_p97.5"], 3),
            ],
            "null_single_range": [round(null["p2.5"], 3), round(null["p97.5"], 3)],
            "null_p": null["geo_mean_p"],
            "sites": sites,
        }
    inside = regions[
        (regions["scene_kind"] == "brain_coral_scene")
        & (regions["region"] == "brain_coral")
        & regions["trough_over_ridge"].notna()
    ]
    # rocks on ridges per rock in troughs, inside brain coral, per scene
    out["ridge_over_trough"] = [
        {"scene": r["scene"], "value": round(1 / float(r["trough_over_ridge"]), 2)}
        for _, r in inside.iterrows()
    ]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=ROOT / "site" / "public" / "data")
    ap.add_argument(
        "--thermal",
        type=Path,
        default=ROOT / "story" / "data" / "vetted_sites_thermal_inertia.csv",
    )
    ap.add_argument(
        "--rocks", type=Path, default=ROOT / "story" / "data" / "rocks_by_scene.csv"
    )
    ap.add_argument(
        "--thermal-local",
        type=Path,
        default=ROOT / "story" / "data" / "thermal_by_site.csv",
    )
    ap.add_argument(
        "--rock-survey", type=Path, default=ROOT / "story" / "data" / "rock_survey"
    )
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    for p in (
        a.data / "results.json",
        a.data / "env.json",
        a.thermal,
        a.rocks,
        a.thermal_local,
    ):
        if not p.exists():
            ap.error(f"{p} not found")
    env = env_contrasts(a.data)
    env["rejected"] += thermal_contrasts(a.thermal)
    env["rejected"] = _finish(
        [
            {k: v for k, v in r.items() if not k.startswith(("p_holm", "p_fine_holm"))}
            for r in env["rejected"]
        ]
    )
    out = {
        "generated_by": "story/make_contrast.py",
        "n_perm": N_PERM,
        "alpha": ALPHA,
        "controls": {
            "band": "HiRISE images at the same latitude (2.5° bins) where the classifier found nothing",
            "region": "HiRISE images where the classifier found nothing, in the same 2.5° latitude bin and 10° longitude box",
            "rejected": "images the scientists looked at and rejected, same latitude bins",
        },
        "tests": env,
        "local": {
            "control": "random patches the shape of the brain coral mask, elsewhere in the same scene (500 draws; "
            "stereo pairs averaged into one site; a site counts when brain coral falls outside their 2.5–97.5% range; the scene is the unit: a sign test "
            "across sites, Holm-corrected, and outside the range in more than half of them)",
            "source": "frost heave thread, site/scripts/rock_patches.py (Brain-Coral-Network PR 3)",
            "rows": rock_contrasts(a.rocks),
            "null_rows": rock_contrasts(a.rocks, control=1),
        },
        "thermal_local": thermal_local(a.thermal_local),
        "rocks_matched": rocks_matched(a.rock_survey),
        "thermal_night": thermal_night(a.thermal_local),
    }
    path = a.out or a.data / "contrast.json"
    with path.open("w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    for c, rows in env.items():
        for r in rows:
            print(
                f"{c:9s} {r['label']:45s} AUC {r['auc']:.2f} p {r['p_holm']:.3f}/{r['p_fine_holm']:.3f} "
                f"{'DISTINGUISHES' if r['distinguishes'] else ''}"
            )
    print(
        "thermal_local",
        json.dumps(out["thermal_local"]["confirmed"]),
        json.dumps(out["thermal_local"]["rejected"]),
        out["thermal_local"]["confirmed_vs_rejected"],
    )
    for k in ("ge_1.0m", "ge_2.0m"):
        r = out["rocks_matched"][k]
        print(
            "rocks_matched",
            k,
            {
                x: r[x]
                for x in (
                    "geo_mean",
                    "below",
                    "above",
                    "p_sign",
                    "p_flip",
                    "null_geo_mean_range",
                )
            },
        )
    print(out["rocks_matched"]["ridge_over_trough"])
    print("thermal_night", out["thermal_night"])
    for r in out["local"]["null_rows"]:
        print(
            f"null      {r['label']:45s} below {r['below']} above {r['above']} of {r['scenes']}"
        )
    for r in out["local"]["rows"]:
        print(
            f"local     {r['label']:45s} below {r['below']} above {r['above']} higher {r['higher']} "
            f"of {r['scenes']} p {r['p']:.3f} holm {r['p_holm']:.3f} {r['verdict']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
