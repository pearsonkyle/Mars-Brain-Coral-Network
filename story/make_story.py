"""Build ``site/public/data/story.json``: every number on the Story page, from files in the repos.

Inputs (all committed somewhere public):

* ``site/public/data/results.json``: the 58,209 searched HiRISE images with their classifier
  coverage and vetting status (written by ``site/scripts/export_results.py``).
* ``story/data/images_env.csv.gz``: SWIM ice consistency and MOLA elevation and slope at the
  45,382 image centres between 60°S and 60°N (written by ``story/sample_env.py``).
* ``story/data/morgan2025_table1.csv``: crater retention ages of brain coral terrain,
  transcribed from Morgan et al. (2025), PSJ 6:200, Table 1.
* The Mars-Liquid-Water-Climatology repository (``--climate``): the thermal and ice model's grid
  (``data/results/freeze_thaw_grid.npz``, ``ice_table_elevation.npz``), the pole-to-pole summary
  (``freeze_thaw_history.csv``) and the 20 Myr history the explorer plays (``web/public/data/history.json``).

Usage::

    python story/make_story.py --climate ../Mars-Liquid-Water-Climatology
"""

from __future__ import annotations

import argparse
import base64
import csv
import itertools
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "story" / "data"
OUT = ROOT / "site" / "public" / "data" / "story.json"

STATUS = ["searched", "flagged", "vetted_no", "vetted_maybe", "vetted_yes"]
TIERS = {"strong": (2.0, np.inf), "moderate": (0.5, 2.0), "weak": (0.05, 0.5)}
VETTED_WEIGHT = {"vetted_yes": 1.0, "vetted_maybe": 0.5, "vetted_no": 0.0}
NORTH_BAND = (30.0, 50.0)
ACTIVE_FRACTION = 0.05  # a band counts as active when this share of its latitudes thaw


# ---------------------------------------------------------------- detections


def tier_of(coverage_pct: float) -> str:
    """Candidate tier from the share of the image the segmentation marks (percent)."""
    for name, (lo, hi) in TIERS.items():
        lo_ok = coverage_pct > lo if name == "strong" else coverage_pct >= lo
        if lo_ok and (coverage_pct <= hi if name == "moderate" else coverage_pct < hi):
            return name
    return "none"


def tier_precision(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Share of vetted images in each tier that people called brain coral (maybe counts half)."""
    vetted = df[df["status"].isin(list(VETTED_WEIGHT))]
    tiers = vetted["coverage"].map(tier_of)
    out: dict[str, dict[str, float]] = {}
    for name in TIERS:
        sel = vetted[tiers == name]
        w = sel["status"].map(VETTED_WEIGHT)
        out[name] = {"n": len(sel), "precision": float(w.mean()) if len(sel) else 0.0}
    return out


def image_weights(df: pd.DataFrame, prec: dict[str, dict[str, float]]) -> np.ndarray:
    """Expected brain coral per image: the vetting where people looked, else the tier's precision."""
    w = np.zeros(len(df))
    for i, (status, cov) in enumerate(zip(df["status"], df["coverage"], strict=True)):
        if status in VETTED_WEIGHT:
            w[i] = VETTED_WEIGHT[status]
        else:
            tier = tier_of(float(cov))
            w[i] = prec[tier]["precision"] if tier in prec else 0.0
    return w


def calibration(df: pd.DataFrame, prec: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Vetted images with a tier: brain coral people found against what tier precision predicts."""
    vetted = df[df["status"].isin(list(VETTED_WEIGHT))]
    tiers = vetted["coverage"].map(tier_of)
    sel = vetted[tiers.isin([t for t in prec if t in TIERS])]
    observed = float(sel["status"].map(VETTED_WEIGHT).sum())
    expected = float(sum(prec[tier_of(c)]["precision"] for c in sel["coverage"]))
    return {
        "n": len(sel),
        "observed": observed,
        "expected": expected,
        "ratio": observed / expected if expected > 0 else None,
    }


def missed_by_segmentation(df: pd.DataFrame) -> dict[str, int]:
    """Vetted brain coral (yes or maybe) in images where the segmentation marked under 0.05%."""
    vetted = df[df["status"].isin(list(VETTED_WEIGHT))]
    untiered = vetted[vetted["coverage"].map(tier_of) == "none"]
    return {
        "yes": int((untiered["status"] == "vetted_yes").sum()),
        "maybe": int((untiered["status"] == "vetted_maybe").sum()),
        "vetted_yes": int((vetted["status"] == "vetted_yes").sum()),
    }


def scale_unvetted(w: np.ndarray, status: pd.Series, ratio: float) -> np.ndarray:
    """Image weights with every unvetted one multiplied by a calibration ratio (at most 1)."""
    vetted = status.isin(list(VETTED_WEIGHT)).to_numpy()
    return np.where(vetted, w, np.minimum(w * ratio, 1.0))


def setting(
    joined: pd.DataFrame, band: tuple[float, float], max_slope: float
) -> dict[str, dict[str, float | int]]:
    """MOLA elevation and 2 km slope of vetted brain coral against searched images in a band."""

    def summary(d: pd.DataFrame) -> dict[str, float | int]:
        return {
            "n": len(d),
            "elev_median_m": float(d["elev_m"].median()),
            "slope_median_deg": float(d["slope_deg_2km"].median()),
            "share_slope_le_max": float((d["slope_deg_2km"] <= max_slope).mean()),
        }

    yes = joined[joined["status"] == "vetted_yes"]
    searched = joined[(joined["status"] == "searched") & joined["lat"].between(*band)]
    return {"brain_coral": summary(yes), "searched_band": summary(searched)}


def weight_sigma(
    df: pd.DataFrame, prec: dict[str, dict[str, float]]
) -> tuple[np.ndarray, np.ndarray]:
    """Each image's tier ("vetted" when people looked) and the error of its weight.

    An unvetted image's weight is its tier's precision, measured on n vetted images, so it
    carries that estimate's error sqrt(p(1 - p) / n); every image of a tier shares it.
    """
    tiers = np.empty(len(df), dtype=object)
    sigma = np.zeros(len(df))
    for i, (status, cov) in enumerate(zip(df["status"], df["coverage"], strict=True)):
        if status in VETTED_WEIGHT:
            tiers[i] = "vetted"
            continue
        t = tier_of(float(cov))
        tiers[i] = t
        if t in prec and prec[t]["n"] > 0:
            p = prec[t]["precision"]
            sigma[i] = math.sqrt(p * (1 - p) / prec[t]["n"])
    return tiers, sigma


def rate_by(
    x: np.ndarray,
    w: np.ndarray,
    edges: list[float],
    tier: np.ndarray | None = None,
    sigma: np.ndarray | None = None,
) -> list[dict[str, float]]:
    """Share of images with brain coral per bin of ``x``, with its error.

    ``err_counting`` treats each image as a Bernoulli trial with p = w. With ``tier`` and
    ``sigma`` the error also carries each tier's precision error, shared by all its images.
    """
    rows = []
    for lo, hi in itertools.pairwise(edges):
        sel = (x >= lo) & (x < hi)
        n = int(sel.sum())
        ws = w[sel]
        counting = float(np.sum(ws * (1 - ws)))
        shared = 0.0
        if tier is not None and sigma is not None and n:
            for t in set(tier[sel]) - {"vetted", "none"}:
                shared += float(np.sum(sigma[sel][tier[sel] == t])) ** 2
        rows.append(
            {
                "lo": float(lo),
                "hi": float(hi),
                "n": n,
                "expected": float(ws.sum()),
                "rate": float(ws.mean()) if n else 0.0,
                "err": math.sqrt(counting + shared) / n if n else 0.0,
                "err_counting": math.sqrt(counting) / n if n else 0.0,
            }
        )
    return rows


def half_max_band(centres: np.ndarray, rate: np.ndarray) -> tuple[float, float]:
    """Latitudes where a peaked profile crosses half its maximum, by linear interpolation."""
    k = int(np.argmax(rate))
    half = rate[k] / 2
    lo_i = k
    while lo_i > 0 and rate[lo_i - 1] >= half:
        lo_i -= 1
    hi_i = k
    while hi_i < len(rate) - 1 and rate[hi_i + 1] >= half:
        hi_i += 1

    def cross(a: int, b: int) -> float:
        if a < 0 or a >= len(rate) or rate[a] == rate[b]:
            return float(centres[b])
        return float(
            centres[a]
            + (half - rate[a]) * (centres[b] - centres[a]) / (rate[b] - rate[a])
        )

    return cross(lo_i - 1, lo_i), cross(hi_i + 1, hi_i)


# ---------------------------------------------------------------- model


def equatorward_edge(
    abs_lat: np.ndarray, value: np.ndarray, threshold: float
) -> float | None:
    """Lowest latitude (sorted ascending) where ``value`` reaches ``threshold``, interpolated linearly.

    NaN values count as below the threshold, so this also finds the edge of stable ice from a
    depth grid passed as ``np.isfinite(z)``.
    """
    v = np.nan_to_num(np.asarray(value, dtype=float), nan=-np.inf)
    hit = np.flatnonzero(v >= threshold)
    if not len(hit):
        return None
    k = int(hit[0])
    if k == 0 or not np.isfinite(v[k - 1]):
        return float(abs_lat[k])
    return float(
        abs_lat[k - 1]
        + (threshold - v[k - 1]) * (abs_lat[k] - abs_lat[k - 1]) / (v[k] - v[k - 1])
    )


def decode_codes(b64: str) -> np.ndarray:
    """The explorer's per-latitude state: 0 no ice, 1 ice that never warms, 2 + n for n cycles a year."""
    return np.frombuffer(base64.b64decode(b64), dtype=np.uint8)


def activity_timeline(
    hist: dict[str, Any], bands: dict[str, tuple[float, float]], bin_kyr: int = 250
) -> dict[str, list[float]]:
    """Share of each band's latitudes with ice that thaws at least once a year, binned in time."""
    lat = np.asarray(hist["lat"], dtype=float)
    t = np.array([f["t"] for f in hist["frames"]], dtype=float)
    obl = np.array([f["obl"] for f in hist["frames"]], dtype=float)
    codes = np.array([decode_codes(f["s"]) for f in hist["frames"]])
    active = codes >= 3
    start = np.floor(t.min() / bin_kyr) * bin_kyr
    bins = np.arange(start, t.max() + 1, bin_kyr)
    out: dict[str, list[float]] = {"t_kyr": [], "obliquity": []}
    for name in bands:
        out[name] = []
    for b in bins:
        sel = (t >= b) & (t < b + bin_kyr)
        if not sel.any():
            continue
        out["t_kyr"].append(int(b))
        out["obliquity"].append(round(float(obl[sel].mean()), 2))
        for name, (lo, hi) in bands.items():
            m = (lat >= lo) & (lat <= hi)
            out[name].append(round(float(active[sel][:, m].mean()), 4))
    return out


def last_time_at_or_above(
    t: np.ndarray, obl: np.ndarray, threshold: float
) -> float | None:
    """Latest time (kyr, negative = ago) at which the obliquity reached the threshold, frame by frame."""
    hit = np.asarray(obl) >= threshold
    return float(np.asarray(t)[hit].max()) if hit.any() else None


def obliquity_for_ice_depth(rows: list[dict[str, Any]], depth_m: float) -> float | None:
    """Obliquity at which the model's 40N ice table sits at depth_m, interpolated in log depth."""
    pts = sorted((r["ice_table_m"], r["obliquity"]) for r in rows if r["ice_table_m"])
    z = np.log([p[0] for p in pts])
    o = np.array([p[1] for p in pts])
    x = math.log(depth_m)
    if not (z.min() <= x <= z.max()):
        return None
    return float(np.interp(x, z, o))


def polygon_scale(
    rows: list[dict[str, Any]],
    t: np.ndarray,
    obl: np.ndarray,
    depth_m: tuple[float, float] = (0.10, 0.20),
    model_bias: float = 1.0,
) -> dict[str, Any]:
    """When the 40N ice table sat at the depth that gives ~20 m thermal contraction polygons.

    Mellon et al. (2008, JGR 113, E00A23, their Fig. 13a): ~20 m polygons need an ice table slightly
    deeper than 10 cm; below about 20 cm the stresses no longer crack the ground. The depths come
    from that paper, not from a model of ours. ``model_bias`` is how many times too deep the model's
    ice table is (about 8 at the Phoenix site), so the real depths are looked up at that multiple.
    """
    hi = obliquity_for_ice_depth(rows, depth_m[1] * model_bias)
    lo = obliquity_for_ice_depth(rows, depth_m[0] * model_bias)
    if hi is None and lo is not None:
        # Deeper than any stable ice: the window opens where ice first becomes stable.
        hi = min(r["obliquity"] for r in rows if r["ice_table_m"])
    if hi is None or lo is None:
        return {
            "depth_m": list(depth_m),
            "model_bias": model_bias,
            "obliquity_range": None,
            "last_kyr": None,
            "share_20myr": None,
        }
    inside = (np.asarray(obl) >= hi) & (np.asarray(obl) <= lo)
    return {
        "depth_m": list(depth_m),
        "model_bias": model_bias,
        "obliquity_range": [round(hi, 2), round(lo, 2)],
        "last_kyr": float(np.asarray(t)[inside].max()) if inside.any() else None,
        "share_20myr": float(inside.mean()),
    }


def last_active(
    t: list[float], frac: list[float], threshold: float, bin_kyr: int
) -> int | None:
    """End of the latest time bin in which the band was active (kyr, negative = ago)."""
    hits = [ti for ti, f in zip(t, frac, strict=True) if f > threshold]
    return int(max(hits) + bin_kyr) if hits else None


def interp_ice(
    z: np.ndarray, elev: np.ndarray, lat: np.ndarray, e: float, la: float
) -> float:
    """Bilinear interpolation of an ice-table grid ``z[elevation, latitude]`` (NaN: no stable ice)."""
    i = int(np.clip(np.searchsorted(elev, e) - 1, 0, len(elev) - 2))
    j = int(np.clip(np.searchsorted(lat, la) - 1, 0, len(lat) - 2))
    fe = (e - elev[i]) / (elev[i + 1] - elev[i])
    fl = (la - lat[j]) / (lat[j + 1] - lat[j])
    fe, fl = float(np.clip(fe, 0, 1)), float(np.clip(fl, 0, 1))
    return float(
        z[i, j] * (1 - fe) * (1 - fl)
        + z[i + 1, j] * fe * (1 - fl)
        + z[i, j + 1] * (1 - fe) * fl
        + z[i + 1, j + 1] * fe * fl
    )


def mann_whitney_p(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided Mann–Whitney U test, normal approximation with the tie correction."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n1, n2 = len(x), len(y)
    allv = np.concatenate([x, y])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv))
    sorted_v = allv[order]
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    u = ranks[:n1].sum() - n1 * (n1 + 1) / 2
    _, counts = np.unique(allv, return_counts=True)
    n = n1 + n2
    var = n1 * n2 / 12 * ((n + 1) - np.sum(counts**3 - counts) / (n * (n - 1)))
    if var <= 0:
        return 1.0
    z = (u - n1 * n2 / 2) / np.sqrt(var)
    return float(math.erfc(abs(z) / math.sqrt(2)))


def thermal_summary(path: Path) -> dict[str, Any]:
    """TES albedo and THEMIS night brightness at vetted sites, 30–50°N, yes against no.

    Nearly every confirmed site is northern, so the north alone keeps like terrain with like.
    """
    t = pd.read_csv(path)
    band = t[t["lat"].between(30, 50)]
    out: dict[str, Any] = {"n_sites": len(t)}
    for col in ("tes_lambert_albedo", "themis_night_dn_contrast"):
        yes = band.loc[band["vetting"] == "yes", col].dropna()
        no = band.loc[band["vetting"] == "no", col].dropna()
        out[col] = {
            "median_yes": round(float(yes.median()), 4),
            "median_no": round(float(no.median()), 4),
            "n_yes": len(yes),
            "n_no": len(no),
            "p": round(mann_whitney_p(yes.to_numpy(), no.to_numpy()), 3),
        }
    return out


LABEL_VALUE = {"yes": 1.0, "maybe": 0.5, "no": 0.0}


def wilson(k: float, n: int, z: float = 1.0) -> tuple[float, float]:
    """Wilson score interval of k successes in n (z = 1: the 1-sigma errors used elsewhere)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def blind_labels(folder: Path) -> dict[str, Any]:
    """Share called brain coral per stratum from the site's blind labelling CSVs (skips left out)."""
    files = sorted(folder.glob("*.csv")) if folder.is_dir() else []
    sums: dict[str, list[float]] = {}
    count = 0
    for f in files:
        with f.open(newline="") as fh:
            for row in csv.DictReader(fh):
                label = row.get("label", "")
                if label not in (*LABEL_VALUE, "skip"):
                    raise ValueError(
                        f"{f.name}: label {label!r} is not yes, maybe, no or skip"
                    )
                count += 1
                if label == "skip":
                    continue
                s = sums.setdefault(row["stratum"], [0.0, 0.0])
                s[0] += LABEL_VALUE[label]
                s[1] += 1
    strata = {}
    for k, (hits, n) in sorted(sums.items()):
        lo, hi = wilson(hits, int(n))
        strata[k] = {"n": int(n), "value": hits / n, "lo": lo, "hi": hi}
    return {"files": len(files), "labels": count, "strata": strata}


def git_head(path: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---------------------------------------------------------------- assemble


def env_columns(images: pd.DataFrame, env: pd.DataFrame) -> dict[str, Any]:
    """SWIM and MOLA values in the order of results.json, rounded, None where not sampled."""
    j = images[["id"]].merge(env, on="id", how="left")
    digits = {"ci_0_1": 3, "ci_1_5": 3, "ci_5": 3, "slope_deg_2km": 2, "elev_m": 0}
    cols: dict[str, list[float | int | None]] = {}
    for col, d in digits.items():
        vals = j[col].to_numpy(dtype=float)
        cols[col] = [
            None if np.isnan(v) else (int(np.rint(v)) if d == 0 else round(float(v), d))
            for v in vals
        ]
    return {"count": len(images), "columns": cols}


def training_transfer(images: pd.DataFrame, cells: pd.DataFrame) -> dict[str, Any]:
    """Does the segmentation, trained on Mensae images only, mark less of brain coral elsewhere?

    For images people confirmed and whose cell size was measured: the rank correlation of the
    segmented area with the wavelength, and the segmented area in Arcadia (16 m cells) against
    everywhere else.
    """
    d = cells[cells["measured"]].merge(images[["id", "coverage"]], on="id")
    ark = d["region"].str.startswith("Arcadia")
    rho = d["coverage"].corr(d["wavelength_m"], method="spearman")
    return {
        "n": len(d),
        "spearman_coverage_wavelength": round(float(rho), 3),
        "median_coverage": {
            "Arcadia": round(float(d.loc[ark, "coverage"].median()), 2),
            "other": round(float(d.loc[~ark, "coverage"].median()), 2),
        },
        "mann_whitney_p": round(
            mann_whitney_p(
                d.loc[ark, "coverage"].to_numpy(), d.loc[~ark, "coverage"].to_numpy()
            ),
            3,
        ),
    }


def load_images() -> pd.DataFrame:
    with (ROOT / "site" / "public" / "data" / "results.json").open() as f:
        res = json.load(f)
    cols = res["columns"]
    df = pd.DataFrame({k: cols[k] for k in ("id", "lat", "lon", "status", "coverage")})
    df["status"] = [
        res["statuses"][s] if isinstance(s, int) else s for s in df["status"]
    ]
    if df["status"].isin(range(5)).any():
        df["status"] = df["status"].map(dict(enumerate(STATUS)))
    return df


def build(climate: Path) -> dict[str, Any]:
    images = load_images()
    statuses = images["status"].value_counts().to_dict()
    prec = tier_precision(images)
    images["w"] = image_weights(images, prec)
    images["wtier"], images["wsigma"] = weight_sigma(images, prec)
    images["tier"] = images["coverage"].map(tier_of)

    env = pd.read_csv(DATA / "images_env.csv.gz")
    joined = images.merge(env, on="id", how="inner")

    # Latitude profile of the detections and of the model.
    edges = list(np.arange(-60, 61, 2.5))
    lat_rows = rate_by(
        images["lat"].to_numpy(),
        images["w"].to_numpy(),
        edges,
        tier=images["wtier"].to_numpy(),
        sigma=images["wsigma"].to_numpy(),
    )
    centres = np.array([(r["lo"] + r["hi"]) / 2 for r in lat_rows])
    rate = np.array([r["rate"] for r in lat_rows])
    north = centres > 0
    obs_band = {
        "N": half_max_band(centres[north], rate[north]),
        "S": tuple(
            -x
            for x in reversed(half_max_band(-centres[~north][::-1], rate[~north][::-1]))
        ),
    }
    swim_by_lat = []
    for r in lat_rows:
        sel = (joined["lat"] >= r["lo"]) & (joined["lat"] < r["hi"])
        swim_by_lat.append(
            round(float(joined.loc[sel, "ci_1_5"].mean()), 3) if sel.any() else None
        )

    grid = np.load(climate / "data" / "results" / "freeze_thaw_grid.npz")
    glat, obl = grid["lat"], list(grid["obliquity"])
    today = obl.index(25.19)
    summary = pd.read_csv(climate / "data" / "results" / "freeze_thaw_history.csv")
    model_lat = []
    for c in centres:
        k = int(np.argmin(np.abs(glat - c)))
        s = summary.iloc[int(np.argmin(np.abs(summary["lat"] - c)))]
        z = float(grid["z_ice"][0, today, k])
        model_lat.append(
            {
                "ice_table_today_m": None if np.isnan(z) else round(z, 3),
                "thaw_share_20myr": round(float(s["frac_both_20myr"]), 4),
                "thaw_share_5myr": round(float(s["frac_both_5myr"]), 4),
            }
        )
    # Model edges on the 1° grid: where ice that thaws covered half the plateau's share of the last
    # 20 Myr (past ice), and where ice is stable today (present ice).
    model_edges: dict[str, dict[str, float | None]] = {}
    for hemi, sign in (("N", 1), ("S", -1)):
        sel = (sign * summary["lat"]) > 0
        alat = (sign * summary.loc[sel, "lat"]).to_numpy()
        order = np.argsort(alat)
        share = summary.loc[sel, "frac_both_20myr"].to_numpy()[order]
        plateau = float(np.max(share))
        gsel = (sign * glat) > 0
        galat = sign * glat[gsel]
        gorder = np.argsort(galat)
        stable_today = np.isfinite(grid["z_ice"][0, today][gsel][gorder]).astype(float)
        model_edges[hemi] = {
            "past_thaw_edge": equatorward_edge(alat[order], share, plateau / 2),
            "present_ice_edge": equatorward_edge(galat[gorder], stable_today, 1.0),
            "plateau_share": plateau,
        }

    # Model ice-table depth at 40°N and -3 km, against obliquity (present perihelion).
    elev_grid = np.load(climate / "data" / "results" / "ice_table_elevation.npz")
    ice40 = []
    for k, o in enumerate(obl):
        z = interp_ice(
            elev_grid["z_ice"][0, k],
            elev_grid["elevation"],
            elev_grid["lat"],
            -3000.0,
            40.0,
        )
        ice40.append(
            {"obliquity": float(o), "ice_table_m": None if np.isnan(z) else round(z, 3)}
        )
    stable = [r["obliquity"] for r in ice40 if r["ice_table_m"] is not None]
    ice40_min_obliquity = min(stable) if stable else None

    # Factors inside the band, per hemisphere.
    factors: dict[str, Any] = {}
    specs = {
        "ci_1_5": ("SWIM ice consistency 1–5 m", [-1.01, 0.1, 0.3, 0.5, 1.01]),
        "ci_0_1": ("SWIM ice consistency 0–1 m", [-1.01, 0.1, 0.3, 0.5, 1.01]),
        "slope_deg_2km": ("Slope over ~2 km (°)", [0, 0.5, 1, 2, 90]),
        "elev_m": (
            "MOLA elevation (m)",
            [-8000, -4000, -3000, -2000, -1000, 0, 2000, 9000],
        ),
    }
    for hemi, sign in (("N", 1), ("S", -1)):
        band = joined[
            (sign * joined["lat"] >= NORTH_BAND[0])
            & (sign * joined["lat"] < NORTH_BAND[1])
        ]
        factors[hemi] = {
            col: {
                "label": label,
                "rows": rate_by(
                    band[col].to_numpy(),
                    band["w"].to_numpy(),
                    e,
                    tier=band["wtier"].to_numpy(),
                    sigma=band["wsigma"].to_numpy(),
                ),
            }
            for col, (label, e) in specs.items()
        }
        factors[hemi]["band_rate"] = float(band["w"].mean())
        factors[hemi]["n"] = len(band)

    # The southern rate with tier precision scaled to what southern vetting found.
    south_cal = calibration(images[images["lat"] < 0], prec)
    south_band = joined[
        (-joined["lat"] >= NORTH_BAND[0]) & (-joined["lat"] < NORTH_BAND[1])
    ]
    south_rate_calibrated = (
        float(
            scale_unvetted(
                south_band["w"].to_numpy(), south_band["status"], south_cal["ratio"]
            ).mean()
        )
        if south_cal["ratio"] is not None
        else None
    )

    # History: when did the bands stop thawing, against the crater ages.
    with (climate / "web" / "public" / "data" / "history.json").open() as f:
        hist = json.load(f)
    bands = {"N": (33.7, 45.4), "S": (-49.1, -29.8)}
    timeline = activity_timeline(hist, bands, bin_kyr=250)
    smooth = {
        h: list(pd.Series(timeline[h]).rolling(4, min_periods=1).mean()) for h in bands
    }
    end = {
        h: last_active(timeline["t_kyr"], smooth[h], ACTIVE_FRACTION, 250)
        for h in bands
    }
    morgan = pd.read_csv(DATA / "morgan2025_table1.csv")
    fresh = morgan[(morgan["crater_types"] == "fresh")].to_dict(orient="records")
    # Frame by frame (5 kyr): the 250 kyr means of the timeline flatten the obliquity peaks.
    frame_t = np.array([f["t"] for f in hist["frames"]], dtype=float)
    frame_obl = np.array([f["obl"] for f in hist["frames"]], dtype=float)
    last_high = (
        last_time_at_or_above(frame_t, frame_obl, ice40_min_obliquity)
        if ice40_min_obliquity
        else None
    )

    return {
        "generated_by": "story/make_story.py",
        "checks": {
            "calibration": {
                "N": calibration(images[images["lat"] > 0], prec),
                "S": calibration(images[images["lat"] < 0], prec),
            },
            "missed_by_segmentation": missed_by_segmentation(images),
            "south_band_rate_calibrated": south_rate_calibrated,
            "setting": setting(joined, (35.0, 46.0), max_slope=3.0),
            "blind_labels": blind_labels(DATA / "labels"),
            "training_transfer": training_transfer(
                images, pd.read_csv(ROOT / "cellsize" / "results" / "images.csv")
            ),
        },
        "climate_commit": git_head(climate),
        "counts": {
            "searched": len(images),
            "statuses": {k: int(v) for k, v in statuses.items()},
            "with_env": len(joined),
            "tiers": {
                t: int(
                    (
                        images.loc[~images["status"].isin(list(VETTED_WEIGHT)), "tier"]
                        == t
                    ).sum()
                )
                for t in TIERS
            },
        },
        "tier_precision": prec,
        "latitude": {
            "rows": [
                {**r, "swim_ci_1_5": s, **m}
                for r, s, m in zip(lat_rows, swim_by_lat, model_lat, strict=True)
            ],
            "observed_band": {
                k: [round(v[0], 1), round(v[1], 1)] for k, v in obs_band.items()
            },
            "model_edges": model_edges,
            "explorer_bands": {k: list(v) for k, v in bands.items()},
        },
        "factors": factors,
        "ice_40N_by_obliquity": ice40,
        "ice_40N_min_obliquity": ice40_min_obliquity,
        "timeline": {
            **timeline,
            "smoothed": {h: [round(x, 4) for x in smooth[h]] for h in bands},
        },
        "model_end_of_thaw_kyr": end,
        "last_obliquity_above_ice40_kyr": last_high,
        "polygon_scale": polygon_scale(ice40, frame_t, frame_obl),
        # The model's ice table is about 8 times too deep at the Phoenix site (climate VALIDATION.md).
        "polygon_scale_phoenix_bias": polygon_scale(
            ice40, frame_t, frame_obl, model_bias=8.0
        ),
        "morgan2025_fresh": fresh,
        "thermal": thermal_summary(DATA / "vetted_sites_albedo_nightir.csv"),
        "model_albedo": float(grid["surface_albedo"][0]),
        "model_inertia": float(grid["surface_inertia"][0]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--climate",
        type=Path,
        required=True,
        help="path to a Mars-Liquid-Water-Climatology checkout",
    )
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument(
        "--env-out",
        type=Path,
        default=OUT.parent / "env.json",
        help="SWIM and MOLA values per image, for the site's estimate tool",
    )
    args = ap.parse_args()
    if not (args.climate / "data" / "results" / "freeze_thaw_grid.npz").exists():
        raise SystemExit(
            f"{args.climate} does not look like a Mars-Liquid-Water-Climatology checkout"
        )
    story = build(args.climate)
    args.out.write_text(json.dumps(story, separators=(",", ":")))
    env = env_columns(load_images(), pd.read_csv(DATA / "images_env.csv.gz"))
    args.env_out.write_text(json.dumps(env, separators=(",", ":")))
    print(f"wrote {args.env_out} ({args.env_out.stat().st_size / 1024:.0f} KB)")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB)")
    print(
        "observed band",
        story["latitude"]["observed_band"],
        "model edges",
        story["latitude"]["model_edges"],
    )
    print(
        "model end of thaw (kyr)",
        story["model_end_of_thaw_kyr"],
        "ice at 40N needs obliquity >=",
        story["ice_40N_min_obliquity"],
    )
    print("tier precision", story["tier_precision"])


if __name__ == "__main__":
    main()
