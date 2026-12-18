"""Detection rates: from the classifier's segmented share and people's vetting to brain coral per image.

Numpy and pandas only, no plotting, no network. `story/make_story.py` builds the published numbers from these
functions, and the site's "Your own estimate" page is a port of them (tested equal).
"""

from __future__ import annotations

import csv
import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

STATUS = ["searched", "flagged", "vetted_no", "vetted_maybe", "vetted_yes"]

TIERS = {"strong": (2.0, np.inf), "moderate": (0.5, 2.0), "weak": (0.05, 0.5)}

VETTED_WEIGHT = {"vetted_yes": 1.0, "vetted_maybe": 0.5, "vetted_no": 0.0}

ACTIVE_FRACTION = 0.05  # a band counts as active when this share of its latitudes thaw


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


def training_transfer(images: pd.DataFrame, cells: pd.DataFrame) -> dict[str, Any]:
    """Does the segmentation, trained on Mensae images only, mark less of brain coral elsewhere?

    For images people confirmed and whose cell size was measured: the rank correlation of the
    segmented area with the wavelength, and the segmented area in Arcadia (16 m cells) against
    everywhere else.
    """
    d = cells[cells["measured"]].merge(images[["id", "coverage"]], on="id")
    ark = d["region"].str.startswith("Arcadia")
    rho = spearman(d["coverage"], d["wavelength_m"])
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


def spearman(x: ArrayLike, y: ArrayLike) -> float:
    """Spearman rank correlation (average ranks for ties), without scipy."""
    rx = pd.Series(np.asarray(x, dtype=float)).rank().to_numpy()
    ry = pd.Series(np.asarray(y, dtype=float)).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])
