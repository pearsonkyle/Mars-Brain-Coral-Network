"""Brain coral wavelength against latitude, elevation, ice and region; figures and docs/CELLSIZE.md.

Reads what ``cellsize/survey.py`` wrote (``cellsize/results/windows.csv``) with the SWIM ice and
MOLA terrain at each image centre (``cellsize/data/vetted_env.csv``, copied from
``story/data/images_env.csv.gz``, which ``story/sample_env.py`` samples) and the hand
measurements (``cellsize/data/hand_check.csv``). Writes

* ``cellsize/results/images.csv``: one row per image (median wavelength of its windows),
* ``cellsize/results/summary.json``: every number quoted in docs/CELLSIZE.md,
* ``cellsize/figures/*.png|pdf|csv``: publication stills on white, 2000 px wide, data beside,
* ``docs/CELLSIZE.md``: the write-up (generated: edit this script, not the file).

Usage::

    python cellsize/analyze.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "cellsize"
MIN_WINDOWS = 3
RNG = np.random.default_rng(20261215)
N_PERM = 20000
N_BOOT = 5000

REGIONS = [
    # name, test on (lat, lon east 0-360)
    ("Deuteronilus–Protonilus–Nilosyrtis Mensae", lambda la, lo: (la > 0) & (lo < 80)),
    (
        "Utopia and Elysium (80–160°E)",
        lambda la, lo: (la > 0) & (lo >= 80) & (lo < 160),
    ),
    ("Arcadia (160–240°E)", lambda la, lo: (la > 0) & (lo >= 160) & (lo < 240)),
    ("Other northern", lambda la, lo: (la > 0) & (lo >= 240)),
    ("Southern hemisphere", lambda la, lo: la < 0),
]


# --- statistics (numpy only, so the numbers can be checked without scipy) ---


def rank(x: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i : j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return r


def spearman(x: np.ndarray, y: np.ndarray, n_perm: int = N_PERM) -> dict[str, float]:
    """Spearman's rho with a two-sided permutation p-value."""
    ok = np.isfinite(x) & np.isfinite(y)
    rx, ry = rank(x[ok]), rank(y[ok])
    rx, ry = rx - rx.mean(), ry - ry.mean()
    rho = float(np.dot(rx, ry) / math.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    perms = np.array(
        [np.dot(rx, RNG.permutation(ry)) for _ in range(n_perm)]
    ) / math.sqrt(np.dot(rx, rx) * np.dot(ry, ry))
    p = float((np.sum(np.abs(perms) >= abs(rho) - 1e-12) + 1) / (n_perm + 1))
    return {"rho": round(rho, 3), "p": round(p, 4), "n": int(ok.sum())}


def theil_sen(x: np.ndarray, y: np.ndarray) -> float:
    i, j = np.triu_indices(len(x), 1)
    dx = x[j] - x[i]
    keep = dx != 0
    return float(np.median((y[j] - y[i])[keep] / dx[keep]))


def slope_ci(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Theil–Sen slope with a bootstrap 95% interval over images."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    boots = []
    for _ in range(1000):
        idx = RNG.integers(0, len(x), len(x))
        if np.ptp(x[idx]) > 0:
            boots.append(theil_sen(x[idx], y[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "slope": round(theil_sen(x, y), 3),
        "lo": round(float(lo), 3),
        "hi": round(float(hi), 3),
        "n": len(x),
    }


def median_ci(v: np.ndarray) -> dict[str, float]:
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"median": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    boots = np.median(RNG.choice(v, (N_BOOT, len(v))), axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "median": round(float(np.median(v)), 2),
        "lo": round(float(lo), 2),
        "hi": round(float(hi), 2),
        "n": len(v),
    }


def mann_whitney(
    a: np.ndarray, b: np.ndarray, n_perm: int = N_PERM
) -> dict[str, float]:
    """Difference of medians and a two-sided permutation p-value on the rank-sum."""
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    both = np.concatenate([a, b])
    r = rank(both)
    obs = r[: len(a)].sum()
    expect = len(a) * (len(both) + 1) / 2
    sims = np.array([RNG.permutation(r)[: len(a)].sum() for _ in range(n_perm)])
    p = float(
        (np.sum(np.abs(sims - expect) >= abs(obs - expect) - 1e-9) + 1) / (n_perm + 1)
    )
    return {
        "diff_median": round(float(np.median(a) - np.median(b)), 2),
        "p": round(p, 4),
        "n_a": len(a),
        "n_b": len(b),
    }


def ols(
    design: np.ndarray, y: np.ndarray, names: list[str]
) -> dict[str, dict[str, float]]:
    """Least squares with bootstrap 95% intervals (cases resampled)."""
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    boots = []
    for _ in range(2000):
        idx = RNG.integers(0, len(y), len(y))
        c, *_ = np.linalg.lstsq(design[idx], y[idx], rcond=None)
        boots.append(c)
    lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
    return {
        n: {
            "coef": round(float(c), 4),
            "lo": round(float(a), 4),
            "hi": round(float(b), 4),
        }
        for n, c, a, b in zip(names, coef, lo, hi)
    }


# --- tables ---


def load(results: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    win = pd.read_csv(results / "windows.csv")
    skipped = (
        pd.read_csv(results / "skipped.csv")
        if (results / "skipped.csv").exists()
        else pd.DataFrame()
    )
    env = pd.read_csv(HERE / "data" / "vetted_env.csv")
    win["significant"] = win["significant"].astype(str) == "True"
    return win, skipped, env


def per_image(win: pd.DataFrame, env: pd.DataFrame) -> pd.DataFrame:
    good = win[win["significant"]]
    g = good.groupby("id")
    img = pd.DataFrame(
        {
            "n_windows": win.groupby("id").size(),
            "n_ring": g.size(),
            "wavelength_m": g["wavelength_m"].median(),
            "wavelength_q25": g["wavelength_m"].quantile(0.25),
            "wavelength_q75": g["wavelength_m"].quantile(0.75),
            "excess_wavelength_m": g["excess_wavelength_m"].median(),
            "anisotropy": g["anisotropy"].median(),
        }
    ).reset_index()
    first = win.groupby("id").first()[
        [
            "lat",
            "lon",
            "pixel_m",
            "incidence_deg",
            "sub_solar_azimuth_deg",
            "north_azimuth_deg",
            "solar_longitude_deg",
        ]
    ]
    img = img.merge(first.reset_index(), on="id").merge(env, on="id", how="left")
    img["n_ring"] = img["n_ring"].fillna(0).astype(int)
    img["lon360"] = img["lon"] % 360
    img["region"] = ""
    for name, test in REGIONS:
        img.loc[
            test(img["lat"].to_numpy(), img["lon360"].to_numpy())
            & (img["region"] == ""),
            "region",
        ] = name
    img["measured"] = img["n_ring"] >= MIN_WINDOWS
    return img.sort_values("id").reset_index(drop=True)


def hand_check(win: pd.DataFrame) -> dict[str, object]:
    hand = pd.read_csv(HERE / "data" / "hand_check.csv")
    j = hand.merge(win, on=["id", "window"], how="left")
    rated = j.dropna(subset=["hand_m"])
    out: dict[str, object] = {
        "n_windows": len(hand),
        "n_rated": len(rated),
        "n_no_pattern": int(hand["hand_m"].isna().sum()),
    }
    for col in ("wavelength_m", "excess_wavelength_m", "acf_wavelength_m"):
        r = np.log(rated[col] / rated["hand_m"])
        out[col] = {
            "median_ratio": round(float(np.exp(np.median(r))), 3),
            "scatter_pct": round(float(100 * np.std(r)), 1),
            "r_log": round(
                float(np.corrcoef(np.log(rated[col]), np.log(rated["hand_m"]))[0, 1]), 3
            ),
            "within_25pct": int(np.sum(np.abs(r) <= math.log(1.25))),
        }
    no_pat = j[j["hand_m"].isna()]
    out["no_pattern_ratio"] = [round(float(v), 1) for v in no_pat["peak_ratio"]]
    out["table"] = (
        rated[["id", "window", "hand_m", "wavelength_m", "excess_wavelength_m"]]
        .round(2)
        .to_dict("records")
    )
    return out


def binned_check(
    win: pd.DataFrame, thumbs: Path, n: int = 200
) -> dict[str, float] | None:
    """Measure 0.25 m windows again from their 0.5 m thumbnails: does the pixel scale move the wavelength?"""
    import sys

    from PIL import Image

    sys.path.insert(0, str(ROOT))
    from cellsize import measure

    sel = win[(win["pixel_m"] == 0.25) & win["significant"]]
    sel = sel[
        [(thumbs / f"{r.id}_w{int(r.window)}.jpg").exists() for r in sel.itertuples()]
    ]
    if len(sel) < 20:
        return None
    sel = sel.sample(min(n, len(sel)), random_state=1)
    lam = np.array(
        [
            measure.measure_wavelength(
                np.asarray(Image.open(thumbs / f"{r.id}_w{int(r.window)}.jpg"), float),
                0.5,
            ).wavelength_m
            for r in sel.itertuples()
        ]
    )
    lr = np.log(lam / sel["wavelength_m"].to_numpy())
    return {
        "n": len(sel),
        "median_ratio": round(float(np.exp(np.nanmedian(lr))), 3),
        "within_10pct": round(float(np.nanmean(np.abs(lr) <= math.log(1.1))), 3),
    }


def controls(results: Path) -> dict[str, object] | None:
    """The same measurement on clear ground within 1 km of brain coral and in rejected look-alike images."""
    base = results / "controls"
    out: dict[str, object] = {}
    sets = {
        "inside": results / "windows.csv",
        "outside": base / "outside_windows.csv",
        "rejected": base / "rejected_windows.csv",
    }
    if not all(p.exists() for p in sets.values()):
        return None
    for name, path in sets.items():
        w = pd.read_csv(path)
        w["significant"] = w["significant"].astype(str) == "True"
        v = w[w["valid_frac"] >= 0.99]
        g = v[v["significant"]]
        per = g.groupby("id")["wavelength_m"].median()
        n = g.groupby("id").size()
        per = per[n >= MIN_WINDOWS]
        out[name] = {
            "images": int(w["id"].nunique()),
            "windows": len(v),
            "ring_fraction": round(float(v["significant"].mean()), 3),
            "peak_ratio_median": round(float(v["peak_ratio"].median()), 1),
            "window_wavelength_median": round(float(g["wavelength_m"].median()), 2),
            "window_wavelength_p10": round(float(g["wavelength_m"].quantile(0.1)), 2),
            "window_wavelength_p90": round(float(g["wavelength_m"].quantile(0.9)), 2),
            "image_median": median_ci(per.to_numpy()),
        }
    ins = pd.read_csv(sets["inside"])
    outs = pd.read_csv(sets["outside"])
    for f in (ins, outs):
        f["significant"] = f["significant"].astype(str) == "True"
    a = ins[ins["significant"]].groupby("id")["wavelength_m"].median()
    b = (
        outs[outs["significant"] & (outs["valid_frac"] >= 0.99)]
        .groupby("id")["wavelength_m"]
        .median()
    )
    both = a.index.intersection(b.index)
    d = np.log(a[both] / b[both])
    out["paired_inside_over_outside"] = {
        "images": len(both),
        "median_ratio": round(float(np.exp(np.median(d))), 3),
        "longer_inside": int((d > 0).sum()),
    }
    return out


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm–Bonferroni adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        adj[k] = round(run, 4)
    return adj


def summarise(
    win: pd.DataFrame, skipped: pd.DataFrame, img: pd.DataFrame
) -> dict[str, object]:
    m = img[img["measured"]]
    north = m[(m["lat"] > 30) & (m["lat"] < 50)]
    lam = m["wavelength_m"].to_numpy()
    s: dict[str, object] = {}
    s["images"] = {
        "confirmed": int(
            win["id"].nunique() + (skipped["id"].nunique() if len(skipped) else 0)
        ),
        "with_windows": int(win["id"].nunique()),
        "skipped": skipped.groupby("reason").size().to_dict() if len(skipped) else {},
        "measured": len(m),
        "too_few_rings": int((~img["measured"]).sum()),
    }
    valid = win[win["valid_frac"] >= 0.99]
    s["windows"] = {
        "total": len(win),
        "valid": len(valid),
        "with_ring": int(win["significant"].sum()),
        "ring_fraction": round(float(win["significant"].sum() / max(len(valid), 1)), 3),
    }
    good = win[win["significant"]]
    s["wavelength_windows"] = {
        "median": round(float(good["wavelength_m"].median()), 2),
        "p10": round(float(good["wavelength_m"].quantile(0.1)), 2),
        "p90": round(float(good["wavelength_m"].quantile(0.9)), 2),
    }
    s["wavelength_images"] = median_ci(lam)
    s["wavelength_images"].update(
        {
            "p10": round(float(np.percentile(lam, 10)), 2),
            "p90": round(float(np.percentile(lam, 90)), 2),
        }
    )
    s["share_images_5_15m"] = round(float(np.mean((lam >= 5) & (lam <= 15))), 3)
    s["share_images_8_12m"] = round(float(np.mean((lam >= 8) & (lam <= 12))), 3)
    # Within- against between-image spread (log wavelength).
    lg = np.log(good["wavelength_m"])
    within = float(good.assign(l=lg).groupby("id")["l"].var().mean())
    s["between_image_share_of_variance"] = round(float(1 - within / lg.var()), 3)
    s["anisotropy_median"] = round(float(m["anisotropy"].median()), 3)

    tests = {}
    for col, label in [
        ("lat", "latitude (all measured)"),
        ("elev_m", "MOLA elevation"),
        ("ci_0_1", "SWIM ice consistency 0–1 m"),
        ("ci_1_5", "SWIM ice consistency 1–5 m"),
        ("ci_5", "SWIM ice consistency >5 m"),
        ("slope_deg_2km", "MOLA slope at 2 km"),
        ("pixel_m", "image pixel scale"),
        ("incidence_deg", "solar incidence"),
        ("solar_longitude_deg", "season (Ls)"),
    ]:
        tests[col] = {"label": label, **spearman(m[col].to_numpy(float), lam)}
    tests["lat_north_band"] = {
        "label": "latitude, 30–50°N only",
        **spearman(north["lat"].to_numpy(float), north["wavelength_m"].to_numpy()),
    }
    mens = m[m["region"] == REGIONS[0][0]]
    tests["lat_mensae"] = {
        "label": "latitude, Mensae only",
        **spearman(mens["lat"].to_numpy(float), mens["wavelength_m"].to_numpy()),
    }
    tests["elev_mensae"] = {
        "label": "elevation, Mensae only",
        **spearman(mens["elev_m"].to_numpy(float), mens["wavelength_m"].to_numpy()),
    }
    tests["ci_0_1_mensae"] = {
        "label": "SWIM 0–1 m, Mensae only",
        **spearman(mens["ci_0_1"].to_numpy(float), mens["wavelength_m"].to_numpy()),
    }
    s["spearman"] = tests
    s["slope_per_degree_north"] = slope_ci(
        north["lat"].to_numpy(float), north["wavelength_m"].to_numpy()
    )

    # Latitude with the observing conditions and elevation held fixed (log wavelength, northern band).
    cols = ["lat", "elev_m", "pixel_m", "incidence_deg"]
    nb = north.dropna(subset=cols)
    design = np.column_stack(
        [np.ones(len(nb))] + [(nb[c] - nb[c].mean()) / nb[c].std() for c in cols]
    )
    s["regression_log_wavelength_north"] = {
        "n": len(nb),
        "note": "coefficients per standard deviation of each predictor, on ln(wavelength)",
        "sd": {c: round(float(nb[c].std()), 3) for c in cols},
        "coef": ols(
            design, np.log(nb["wavelength_m"].to_numpy()), ["intercept"] + cols
        ),
    }

    s["latitude_bins"] = []
    for lo, hi in [(30, 35), (35, 38), (38, 40), (40, 42), (42, 45), (45, 50)]:
        sel = m[(m["lat"] >= lo) & (m["lat"] < hi)]
        s["latitude_bins"].append(
            {"lat_lo": lo, "lat_hi": hi, **median_ci(sel["wavelength_m"].to_numpy())}
        )

    s["regions"] = {
        name: median_ci(m.loc[m["region"] == name, "wavelength_m"].to_numpy())
        for name, _ in REGIONS
    }
    mensae = m.loc[m["region"] == REGIONS[0][0], "wavelength_m"].to_numpy()
    arcadia = m.loc[m["region"] == REGIONS[2][0], "wavelength_m"].to_numpy()
    s["arcadia_vs_mensae"] = mann_whitney(arcadia, mensae)
    s["scale_025_vs_05"] = mann_whitney(
        m.loc[m["pixel_m"] == 0.25, "wavelength_m"].to_numpy(),
        m.loc[m["pixel_m"] == 0.5, "wavelength_m"].to_numpy(),
    )
    # Orientation of the wave vector against the sun: illumination picks out ridges facing it.
    sun = (m["sub_solar_azimuth_deg"] - m["north_azimuth_deg"]) % 180
    ori = good.groupby("id")["orientation_deg"].apply(
        lambda v: float(
            np.degrees(np.angle(np.mean(np.exp(2j * np.radians(v))))) / 2 % 180
        )
    )
    d = ((ori.reindex(m["id"]).to_numpy() - sun.to_numpy() + 90) % 180) - 90
    s["orientation_minus_sun_deg"] = {
        "median_abs": round(float(np.nanmedian(np.abs(d))), 1),
        "share_within_30": round(float(np.nanmean(np.abs(d) <= 30)), 3),
        "note": "0 = wave vector along the sun's direction; 45 expected with no relation",
    }
    s["hand_check"] = hand_check(win)
    s["holm"] = holm({k: v["p"] for k, v in s["spearman"].items()})
    return s


# --- figures ---


def figures(
    img: pd.DataFrame, win: pd.DataFrame, s: dict[str, object], out: Path, thumbs: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    out.mkdir(parents=True, exist_ok=True)
    m = img[img["measured"]].copy()
    colors = {
        REGIONS[0][0]: "#1f6f8b",
        REGIONS[1][0]: "#8c6bb1",
        REGIONS[2][0]: "#d95f02",
        REGIONS[3][0]: "#666666",
        REGIONS[4][0]: "#1b9e77",
    }
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), dpi=200)
    ax = axes[0, 0]
    for name, c in colors.items():
        sel = m[m["region"] == name]
        if len(sel):
            ax.errorbar(
                sel["lat"],
                sel["wavelength_m"],
                yerr=[
                    sel["wavelength_m"] - sel["wavelength_q25"],
                    sel["wavelength_q75"] - sel["wavelength_m"],
                ],
                fmt="o",
                ms=4,
                color=c,
                ecolor=c,
                alpha=0.75,
                elinewidth=0.6,
                label=f"{name} ({len(sel)})",
            )
    bins = s["latitude_bins"]
    xs = [(b["lat_lo"] + b["lat_hi"]) / 2 for b in bins if b["n"] >= 3]
    ys = [b["median"] for b in bins if b["n"] >= 3]
    ax.plot(xs, ys, "k-", lw=1.5, label="median per latitude bin")
    ax.axhspan(8, 12, color="0.85", zorder=0, label="10 ± 2 m (Pearson et al. 2024)")
    south = m[m["lat"] < 0]
    ax.set_xlim(32, 48)
    if len(south):
        vals = ", ".join(f"{v:.0f}" for v in south["wavelength_m"])
        ax.text(
            0.98,
            0.02,
            f"Not shown: {len(south)} southern image(s), {vals} m",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7,
            color="0.3",
        )
    ax.set_xlabel("Latitude (°N)")
    ax.set_ylabel("Dominant wavelength (m)")
    ax.set_title("a  Wavelength against latitude (northern band)")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    for ax, col, xlabel, title in [
        (axes[0, 1], "elev_m", "MOLA elevation (m)", "b  Against elevation"),
        (
            axes[1, 0],
            "ci_1_5",
            "SWIM ice consistency, 1–5 m depth",
            "c  Against SWIM ice (1–5 m)",
        ),
    ]:
        for name, c in colors.items():
            sel = m[m["region"] == name]
            ax.scatter(sel[col], sel["wavelength_m"], s=14, color=c, alpha=0.75)
        t = s["spearman"][col]
        ax.set_title(f"{title}   ρ = {t['rho']:.2f}, p {fmt_p(t['p'])}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Dominant wavelength (m)")
    ax = axes[1, 1]
    good = win[win["significant"]]
    edges = np.logspace(np.log10(4), np.log10(45), 36)
    ax.hist(
        good["wavelength_m"],
        bins=edges,
        color="#1f6f8b",
        alpha=0.8,
        label=f"windows ({len(good)})",
    )
    ax.hist(
        m["wavelength_m"],
        bins=edges,
        color="#d95f02",
        alpha=0.8,
        label=f"image medians ({len(m)})",
    )
    ax.axvspan(8, 12, color="0.85", zorder=0)
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 15, 20, 30, 40])
    ax.set_xticklabels(["5", "10", "15", "20", "30", "40"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Dominant wavelength (m)")
    ax.set_ylabel("Count")
    ax.set_title("d  Distribution")
    ax.legend(fontsize=8, frameon=False)
    fig.suptitle(
        "Brain coral wavelength in HiRISE images confirmed by eye (2D Fourier spectra, full resolution)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out / "fig_cellsize_latitude.png")
    fig.savefig(out / "fig_cellsize_latitude.pdf")
    plt.close(fig)
    m[
        [
            "id",
            "lat",
            "lon",
            "region",
            "elev_m",
            "ci_0_1",
            "ci_1_5",
            "ci_5",
            "pixel_m",
            "incidence_deg",
            "n_ring",
            "wavelength_m",
            "wavelength_q25",
            "wavelength_q75",
        ]
    ].to_csv(out / "fig_cellsize_latitude.csv", index=False)

    # Gallery: windows at the 10th, 50th and 90th percentile of the window wavelengths.
    if not thumbs.exists():
        return
    have = good[
        [(thumbs / f"{r.id}_w{int(r.window)}.jpg").exists() for r in good.itertuples()]
    ]
    if not len(have):
        return
    from PIL import Image

    picks = []
    for q in (0.1, 0.5, 0.9):
        target = have["wavelength_m"].quantile(q)
        cand = have.iloc[(have["wavelength_m"] - target).abs().argsort()[:6]]
        picks.append(cand.sort_values("peak_ratio", ascending=False).iloc[0])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), dpi=200)
    rows = []
    for ax, r, q in zip(axes, picks, ("10th", "50th", "90th")):
        im = np.array(Image.open(thumbs / f"{r['id']}_w{int(r['window'])}.jpg"))
        width_m = r["pixel_m"] * r["size_px"]
        crop = round(512 * min(1.0, 150.0 / width_m))
        im = im[:crop, :crop]
        ext = crop / 512 * width_m
        ax.imshow(im, cmap="gray", extent=[0, ext, ext, 0])
        ax.plot([ext * 0.06, ext * 0.06 + 50], [ext * 0.93] * 2, color="white", lw=3)
        ax.text(
            ext * 0.06 + 25, ext * 0.89, "50 m", color="white", ha="center", fontsize=9
        )
        ax.set_title(
            f"{q} percentile: λ = {r['wavelength_m']:.1f} m\n{r['id']}, {r['lat']:.1f}°N",
            fontsize=9,
        )
        ax.set_xlabel("Easting (m)")
        ax.set_ylabel("Southing (m)")
        rows.append(
            {
                k: r[k]
                for k in (
                    "id",
                    "window",
                    "lat",
                    "lon",
                    "pixel_m",
                    "wavelength_m",
                    "row0",
                    "col0",
                    "size_px",
                )
            }
        )
    fig.suptitle(
        "Brain coral at the short, middle and long end of the measured wavelengths (HiRISE RED, north up)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out / "fig_cellsize_gallery.png")
    fig.savefig(out / "fig_cellsize_gallery.pdf")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "fig_cellsize_gallery.csv", index=False)


# --- write-up ---


def fmt_p(p: float) -> str:
    """'< 0.001' or '= 0.123', to follow 'p '."""
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def controls_section(s: dict) -> list[str]:  # type: ignore[type-arg]
    c = s.get("controls")
    if not c:
        return []
    row = lambda name, label: (
        f"| {label} | {c[name]['images']} | {c[name]['windows']} | {100 * c[name]['ring_fraction']:.0f}% | {c[name]['peak_ratio_median']} | "
        f"{c[name]['window_wavelength_median']} ({c[name]['window_wavelength_p10']}–{c[name]['window_wavelength_p90']}) | "
        f"{c[name]['image_median']['median']} (n = {c[name]['image_median']['n']}) |"
    )
    pr = c["paired_inside_over_outside"]
    return [
        "## Controls: is the 20 m specific to brain coral?",
        "",
        (
            "The same survey run on clear ground within 1 km of brain coral in the confirmed images (`--where outside`), and on the "
            "classifier's tiles in images people rejected (`--status vetted_no`)."
        ),
        "",
        "| Windows | Images | Complete windows | With a ring | Median peak ratio | Window wavelength, median (p10–p90), m | Image median, m |",
        "|---|---|---|---|---|---|---|",
        row("inside", "Brain coral (confirmed images, in the mask)"),
        row("outside", "Clear ground beside it (same images)"),
        row("rejected", "Look-alikes (rejected images, in the mask)"),
        "",
        (
            f"* In the {pr['images']} images with both, the wavelength inside is {pr['median_ratio']}× the wavelength beside it "
            f"(longer inside in {pr['longer_inside']}). The ground beside brain coral has a weaker, finer texture (mantle polygons, small pits): "
            "the 20 m scale belongs to brain coral."
        ),
        (
            "* Look-alikes the classifier flagged and people rejected have the same scale and contrast. People rejected them on form "
            "(aeolian, ejecta, deflation, the comments in the vetting table), which a spectrum does not see: the wavelength describes the texture, "
            "and the identification rests on the vetting."
        ),
        "",
    ]


def dtm_section(s: dict) -> list[str]:  # type: ignore[type-arg]
    d = s.get("dtm")
    if not d:
        return []
    a, b = d["image_1m_over_dtm_wavelength"], d["image_over_dtm_wavelength"]
    agree = sum(
        1
        for p in d["per_site"]
        if p.get("image_wavelength_1m_m")
        and abs(math.log(p["image_wavelength_1m_m"] / p["dtm_wavelength_m"]))
        <= math.log(1.15)
    )
    r, asp, io = (
        d["relief_m"],
        d["aspect_relief_over_wavelength"],
        d["relief_inside_over_outside"],
    )
    lines = [
        "## Heights from HiRISE terrain models",
        "",
        (
            f"`cellsize/dtm.py`: {d['windows_inside']} windows of 256 m fully inside brain coral at the {d['sites']} HiRISE DTM sites (1 m posts), "
            f"and {d['windows_outside']} on clear ground beside it."
        ),
        "",
        (
            f"* **Wavelength from heights:** median {d['dtm_wavelength_m']['median']} m (p10–p90 {d['dtm_wavelength_m']['p10']}–{d['dtm_wavelength_m']['p90']}). "
            f"The co-registered ORTHO image averaged to the same 1 m gives {a['median_ratio']}× that per window (scatter {a['scatter_pct']}%). "
            f"Site by site the two agree within 15% at {agree} of {d['sites']} sites; at the others the image reads finer (10–15 m against 15–20 m). "
            "By eye those sites have fine cells near the image's value (ESP_035862_2195: about 10 m), so there the DTM, which smooths below about 3 m, "
            f"leans to the coarser relief and its wavelength is an upper bound. At the ORTHO's own 0.25 m the ratio is {b['median_ratio']}: a finer texture of 7–11 m "
            "on the ridges also stands out."
        ),
        (
            f"* **Ridge relief** (crest to trough at that wavelength, 2√2 × RMS of the band within a factor of two): median {r['median']} m "
            f"(p10–p90 {r['p10']}–{r['p90']}; site medians {r['site_min']}–{r['site_max']} m)."
        ),
        (
            f"* **Relief ÷ wavelength:** {asp['median']} (p10–p90 {asp['p10']}–{asp['p90']}); relief grows with wavelength "
            f"(ρ = {d['relief_vs_wavelength_spearman_windows']} over windows)."
        ),
        f"* **Against the ground beside it** at the same wavelength: relief {io['geo_mean']}× higher inside (geometric mean), higher at {io['higher_inside']} of {io['sites']} sites.",
        *(
            [
                (
                    f"* **Anisotropy of the heights:** median {d['dtm_anisotropy']['median']} (p10–p90 {d['dtm_anisotropy']['p10']}–{d['dtm_anisotropy']['p90']}), "
                    f"against {s['anisotropy_median']} on the images: oblique light about doubles it. A 256 m window holds about 13 wavelengths, so an "
                    "isotropic labyrinth also reads above 0 (0.29 for the synthetic one in site/src/cells/fixtures.json)."
                )
            ]
            if d.get("dtm_anisotropy")
            else []
        ),
        "",
        "| Site | Windows in / out | Wavelength, DTM (m) | Wavelength, image at 1 m (m) | Relief (m) | Relief beside (m) | Relief ÷ wavelength |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in d["per_site"]:
        lines.append(
            f"| {p['site']} | {p['n_inside']} / {p['n_outside']} | {p['dtm_wavelength_m']} | {p.get('image_wavelength_1m_m')} | {p['relief_m']} | "
            f"{p['relief_outside_m']} | {p['aspect']} |"
        )
    lines.append("")
    return lines


# What thaws in the climate model at 40°N over 20 Myr (250 K), from the story page; and published thicknesses.
CLIMATE_THAW_M = (0.03, 0.06)
RAYLEIGH_LAYER_M = (
    5.0  # Ray et al. (1983): convection in the active layer for 20 m cells
)
CRACK_ICE_TABLE_M = (
    0.10,
    0.20,
)  # Mellon et al. (2008): ice-table depth for about 20 m polygons


def heave_comparison(obs: dict, win: pd.DataFrame, s: dict) -> dict:  # type: ignore[type-arg]
    """The frost heave model's observables (site/public/data/heave/observables.json) against the measurements.

    Nothing is simulated here: the model's numbers are read as the heave thread wrote them, measured with
    the same estimator on the model's stone-depth fields.
    """
    last = max(c["iterations"] for c in obs["cases"])
    level = [c for c in obs["cases"] if c["iterations"] == last and c["slope_deg"] == 0]

    def rng(key: str) -> list[float]:
        v = [c[key] for c in level]
        return [round(min(v), 3), round(max(v), 3)]

    d = s.get("dtm") or {}
    good = win[win["significant"]]
    der = obs["derived"]
    spread = next(
        c for c in obs["comparison"] if c["quantity"].startswith("Spread of wavelength")
    )
    return {
        "source": "site/public/data/heave/observables.json (frost heave thread, PR 3)",
        "iterations": last,
        "cases": len(level),
        "layer_m_for_measured": der["layer_m"],
        "wavelength_over_layer": rng("wavelength_over_layer"),
        "sorted_relief_m": der["sorted_relief_m"],
        "gain_per_tenfold_sorting_pct": round(
            100 * (der["wavelength_gain_per_tenfold_sorting"] - 1)
        ),
        "climate_thaw_m": list(CLIMATE_THAW_M),
        "rayleigh_layer_m": RAYLEIGH_LAYER_M,
        "crack_ice_table_m": list(CRACK_ICE_TABLE_M),
        "rows": [
            {
                "quantity": "Spread between images, p90 ÷ p10 of wavelength",
                "model": spread["model"],
                "measured": spread["measured"],
                "verdict": "close: one layer thickness gives up to 1.4, the images 1.6",
            },
            {
                "quantity": "Ring width (half width ÷ peak wavenumber)",
                "model": rng("ring_width"),
                "measured": round(float(good["width_rel"].median()), 3),
                "verdict": "agrees",
            },
            {
                "quantity": "Anisotropy on level ground",
                "model": rng("fourier_anisotropy"),
                "measured": (d.get("dtm_anisotropy") or {}).get("median"),
                "verdict": "heights more directional than the model; images more still (light)",
            },
            {
                "quantity": "Relief ÷ wavelength",
                "model": rng("relief_over_wavelength"),
                "measured": (d.get("aspect_relief_over_wavelength") or {}).get(
                    "median"
                ),
                "verdict": "differs: brain coral is 2.5–3× flatter than sorted relief",
            },
            {
                "quantity": "Relief (m) for the layer that gives 20 m",
                "model": [der["sorted_relief_m"], der["sorted_relief_m"]],
                "measured": (d.get("relief_m") or {}).get("median"),
                "verdict": "differs",
            },
        ],
    }


def heave_section(s: dict) -> list[str]:  # type: ignore[type-arg]
    h = s.get("heave")
    if not h:
        return []
    L = h["layer_m_for_measured"]
    lo, hi = h["wavelength_over_layer"]
    rows = [
        "## Against the frost heave model",
        "",
        (
            f"The frost heave thread measured its model's stone fields with this estimator ({h['cases']} level-ground cases after "
            f"{h['iterations']} iterations; {h['source']}). The model's wavelength is {lo}–{hi} times the freezing layer, so 20 m cells need a "
            f"layer of {L['median']} m (p10–p90 of the images: {L['p10']}–{L['p90']} m). Rayleigh convection in the active layer needs about "
            f"{h['rayleigh_layer_m']:g} m (Ray et al. 1983). Our climate model thaws (250 K) the top {h['climate_thaw_m'][0] * 100:g}–"
            f"{h['climate_thaw_m'][1] * 100:g} cm at 40°N in 20 Myr; cracking over ice needs the ice table {h['crack_ice_table_m'][0] * 100:g}–"
            f"{h['crack_ice_table_m'][1] * 100:g} cm down (Mellon et al. 2008)."
        ),
        "",
        "| Quantity | Model | Measured | |",
        "|---|---|---|---|",
    ]
    for r in h["rows"]:
        m = r["model"]
        model = f"{m[0]}" if m[0] == m[1] else f"{m[0]}–{m[1]}"
        measured = "not measured" if r["measured"] is None else r["measured"]
        rows.append(f"| {r['quantity']} | {model} | {measured} | {r['verdict']} |")
    rel = next(r for r in h["rows"] if r["quantity"] == "Relief ÷ wavelength")
    spread = next(r for r in h["rows"] if r["quantity"].startswith("Spread"))
    rows += [
        "",
        (
            "**The correlations.** In the model the wavelength follows the layer's thickness and little else (fill and squeezing move it "
            f"by up to {spread['model'][1]}× at one thickness, ten times more sorting by {h['gain_per_tenfold_sorting_pct']}%). If an ice table caps the layer, cells are finer where ice is shallower, which is "
            "what the images show (finer where SWIM maps ice within a metre, ρ = "
            f"{s['spearman']['ci_0_1']['rho']}). Thermal contraction cracks predict the same sign: their spacing also grows with the depth of "
            "the ice table (Mellon et al. 2008). So the correlation fits both readings and does not choose between them; what does is the "
            "scale (a metres-thick freezing layer against centimetres of thaw) and the shape (relief ÷ wavelength "
            f"{rel['measured']} against the model's {rel['model'][0]}–{rel['model'][1]}). The model's relief is not simulated: it is Kessler et al.'s (2001) 0.3 m of sorted relief per metre of layer, "
            "while ours is the DTM band within a factor of two of the wavelength. Over every scale in the window (plane "
            f"removed) the relief is {s['dtm']['whole_window_over_band']}× larger, a ratio of {s['dtm']['whole_window_aspect']}, but that adds swells of 50–250 m that are not the cells. "
            "The verdict holds if Kessler's number is the relief of the pattern itself, as their sorted circles' is."
        ),
        "",
    ]
    return rows


def ice_depth_section(s: dict) -> list[str]:  # type: ignore[type-arg]
    """Cell size against the climate model's ice-table depth at each place (cellsize/ice_depth.py)."""
    d = s.get("ice_depth")
    if not d:
        return []
    full = [c for c in d["cases"] if "rho" in c]
    lo, hi = d["mellon_20m_depth_m"]
    best = [c for c in full if c["median_in_mellon_20m_range"]]
    rows = [
        "## Against the climate model's ice-table depth",
        "",
        (
            f"`cellsize/ice_depth.py` reads the equilibrium ice-table depth of the climate repository ({d['source']}) at each image's "
            f"latitude and MOLA elevation, for every obliquity of its grid, and joins images within {d['place_km']:g} km into one place "
            f"({d['images']} images, {d['places']} places). Mellon et al. (2008) put about 20 m polygons over ice {lo * 100:g}–{hi * 100:g} cm "
            "down, smaller ones over shallower ice. Only cases with ice stable at nine places in ten or more are listed."
        ),
        "",
        (
            f"Two shuffles say where the relation lives: depth shuffled only among places in the same {d['lat_band_deg']:g}° band of "
            f"latitude (what depth adds beyond latitude), and only within the same {d['elev_band_m']:g} m band of elevation."
        ),
        "",
        "| Perihelion Ls | Obliquity | Depth, median (p10–p90) | ρ (places) | p | p, within latitude bands | p, within elevation bands | ρ, Mensae only | d ln λ / d ln depth (95%) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in full:
        L = c["loglog"]
        rows.append(
            f"| {c['ls_perihelion']:g}° | {c['obliquity']:g}° | {c['depth_median_m'] * 100:.1f} cm ({c['depth_p10_m'] * 100:.1f}–"
            f"{c['depth_p90_m'] * 100:.1f}) | {c['rho']} | {fmt_p(c['p'])} | {fmt_p(c['p_within_lat_bands'])} | "
            f"{fmt_p(c['p_within_elev_bands'])} | {c['rho_mensae']} ({c['places_mensae']}) | "
            f"{L['slope']} ({L['lo']} to {L['hi']}) |"
        )
    rows.append("")
    if best:
        b = best[0]
        rows.append(
            f"* At {b['obliquity']:g}° obliquity (perihelion at Ls {b['ls_perihelion']:g}°) the model puts the ice {b['depth_median_m'] * 100:.0f} cm down "
            f"at the median place, inside Mellon's range for 20 m polygons, and cells are wider where it is deeper (ρ = {b['rho']}, "
            f"{b['rho_mensae']} in the Mensae alone): the sign contraction cracking predicts."
        )
    rows += [
        (
            f"* The depth at a place follows its elevation (thinner air, less vapour, deeper ice); latitude spans too little to matter. "
            f"So this is the elevation correlation (ρ = {d['rho_elevation_places']} over places; latitude {d['rho_latitude_places']}) "
            "given a mechanism, not a second, independent test: it survives shuffling within latitude bands and vanishes within "
            f"elevation bands (p ≥ {min(c['p_within_elev_bands'] for c in full):.2f} in every case). The model's depth adds nothing "
            "that elevation alone does not."
        ),
        (
            "* The size changes less than Mellon's numbers imply: from 3–6 m polygons at 2–6 cm to 20 m at about 12 cm is a slope near "
            "1.4 in log–log, against the measured 0.1–0.5 where the depths fall in that range. Errors in the model's depth at each "
            "place would flatten the measured slope, so this is a weak tension, not a contradiction."
        ),
        (
            "* At today's orbit (25.19°) the model has no stable ice under any of these places: ice is stable there only at "
            "obliquities of about 30° and more, so the comparison is with the ice of a past, higher obliquity."
        ),
        "",
    ]
    return rows


def thin_crack_section(s: dict) -> list[str]:  # type: ignore[type-arg]
    """Cracks finer than the DTM sees, in the 0.25 m images (cellsize/thin_cracks.py)."""
    c = s.get("thin_cracks")
    if not c:
        return []
    S = c["sets"]
    ph, ins, out = S["phoenix"], S["inside"], S["outside"]

    def line(name: str, d: dict, below: int) -> str:  # type: ignore[type-arg]
        return (
            f"| {name} | {d['windows']} ({d['images']}) | {d['incidence_deg_median']}° | {d['main_wavelength_m_median']} m | "
            f"{d['fine_dominant_windows']} ({d['fine_dominant_share'] * 100:.0f}%) | {d['fine_ring_share'] * 100:.0f}% | "
            f"{below} | {d['closed_net_share'] * 100:.0f}% |"
        )

    return [
        "## Cracks finer than the DTM sees: the 0.25 m images",
        "",
        (
            f"A 1 m DTM misses cracks narrower than about 3 m. `cellsize/thin_cracks.py` takes the central {c['crop_m']:g} m of up to two "
            "brain coral windows and two windows of the ground beside it in every 0.25 m image, downloading only those JPEG 2000 "
            "packets, and the Phoenix landing site as the positive control: polygons 3–6 m across over ice a few centimetres down "
            "(Mellon et al. 2008, 2009), in four images of the same season and a similar sun. Two measures: the window's strongest "
            "ring (2–40 m, the survey's estimator) and a ring of its own between 1.5 and 7 m (`brainterrain.cells.fine_ring`: a "
            "peak at least two bins inside the band, so the flank of a larger ring does not count; `tests/test_fine_ring.py`). "
            "A thin-line detector (`brainterrain.lineaments`, Hessian valleys, `tests/test_lineaments.py`) was tried first: it "
            "finds synthetic crack nets but not the Phoenix polygons, whose troughs show as tone and texture, not dark lines, so "
            "its closed-net count is listed but not used."
        ),
        "",
        "| Set | Windows (images) | Incidence | Strongest ring, median | Strongest ring at 7 m or less | Ring of 1.5–7 m | of these under 5.5 m | Closed line net |",
        "|---|---|---|---|---|---|---|---|",
        line("Phoenix site", ph, c["phoenix_fine_below_5_5m"]),
        line("Brain coral", ins, c["inside_fine_below_5_5m"]),
        line("Ground beside", out, c["outside_fine_below_5_5m"]),
        "",
        (
            f"* The control works: at Phoenix the small polygons are the strongest pattern in every window "
            f"({ph['fine_wavelength_m_median']} m median)."
        ),
        (
            f"* In brain coral the strongest ring is the cells ({ins['main_wavelength_m_median']} m) in all but "
            f"{ins['fine_dominant_windows']} windows. A finer ring shows in {ins['fine_ring_share'] * 100:.0f}%, mostly at 5.7–6.2 m "
            f"just inside the band's top (only {c['inside_fine_below_5_5m']} under 5.5 m), {c['inside_fine_near_harmonic_share'] * 100:.0f}% "
            "of them within 10% of a half, third or quarter of the cell wavelength. A sharp-edged labyrinth makes such harmonics "
            "with no finer pattern at all (`test_a_sharp_labyrinths_harmonics_can_pass_for_a_fine_ring`), and the strongest cases "
            "look like small cells or fine lineations, not polygons."
        ),
        (
            f"* The ground beside brain coral has the fine scale more often than brain coral itself "
            f"({out['fine_dominant_share'] * 100:.0f}% dominant, {out['fine_ring_share'] * 100:.0f}% present): a small-scale texture "
            "of the region, not of brain coral."
        ),
        (
            "* So brain coral shows no Phoenix-like net of 3–6 m polygons at 0.25 m, under a similar sun (incidence near 50°). Cracks "
            "narrower than a pixel or two, without troughs, could still be there; HiRISE cannot see them."
        ),
        "",
    ]


def junction_section(s: dict) -> list[str]:  # type: ignore[type-arg]
    """Cracks or labyrinth, from how the DTM troughs meet (cellsize/junctions.py)."""
    j = s.get("junctions")
    if not j:
        return []
    m, ref, ring = j["measured"], j["references"], j["inside_trough_by_ring_strength"]

    def line(name: str, d: dict) -> str:  # type: ignore[type-arg]
        return (
            f"| {name} | {d['windows']} | {d['junctions_per_cell_median']} | {d['ends_per_junction']} | "
            f"{d['t_share']} | {d['y_share']} |"
        )

    rows = [
        "## How the troughs meet: cracks or labyrinth",
        "",
        (
            "`cellsize/junctions.py` with `brainterrain.junctions`: in each DTM window the heights are band-passed from twice the "
            "wavelength down to a quarter of it, the troughs (below the mean) are thinned to centre lines, spurs under a quarter "
            "wavelength are pruned, and every meeting point's arms are followed a quarter wavelength out. A three-way junction "
            "with a gap of 160° or more is a T; with all gaps between 70° and 160° a Y. Cracks make closed nets: about two "
            "junctions per cell and almost no free ends. A labyrinth makes ends. References are made at the median DTM wavelength "
            "(three seeds each; tests in `tests/test_junctions.py`)."
        ),
        "",
        "| Set | Windows | Junctions per cell (median) | Ends per junction | T share | Y share |",
        "|---|---|---|---|---|---|",
        line("Brain coral, troughs", m["inside_trough"]),
        line("Brain coral, ridges", m["inside_ridge"]),
        line("Ground beside, troughs", m["outside_trough"]),
        *(
            line(f"Brain coral troughs, {k} ring (peak {v['peak_ratio_median']}×)", v)
            for k, v in ring.items()
        ),
        line("Reference: hexagonal crack net", ref["hexagonal crack net_trough"]),
        line("Reference: brick crack net", ref["brick crack net_trough"]),
        line("Reference: labyrinth", ref["labyrinth_trough"]),
        line(
            "Reference: red noise, no pattern",
            ref["red noise, no pattern (k^-3)_trough"],
        ),
        "",
        (
            f"* At 1 m posts brain coral's troughs are not a closed crack net: {m['inside_trough']['ends_per_junction']} free ends per "
            f"junction (crack nets: {ref['hexagonal crack net_trough']['ends_per_junction']}) and "
            f"{m['inside_trough']['junctions_per_cell_median']} junctions per cell (crack nets "
            f"{ref['hexagonal crack net_trough']['junctions_per_cell_median']}–{ref['brick crack net_trough']['junctions_per_cell_median']})."
        ),
        (
            "* The share of T and Y junctions is the same as on the ground beside brain coral and in patternless red noise: the "
            "angles are set by the noise of the surface, not by a junction rule, and do not tell cracks from a labyrinth here."
        ),
        (
            f"* Where the ring is strongest (cleanest pattern) the troughs move toward the labyrinth: junctions per cell "
            f"{ring['weak']['junctions_per_cell_median']} → {ring['strong']['junctions_per_cell_median']}, ends per junction "
            f"{ring['weak']['ends_per_junction']} → {ring['strong']['ends_per_junction']}."
        ),
        (
            "* **Not validated:** DTMs smooth below about 3 m, so cracks narrower than that (a crack inside each trough, or cutting the "
            "ridges) would not be seen and their ends would look free. The test that could see them is the 0.25 m images, where "
            f"oblique light makes troughs and shadows hard to tell apart; it has not been run. {len(j['skipped'])} windows of the 2 m "
            "DTM were skipped (wavelength under 6 posts)."
        ),
        "",
    ]
    return rows


def write_doc(s: dict, path: Path) -> None:  # type: ignore[type-arg]
    w = s["wavelength_images"]
    hc = s["hand_check"]
    sp = s["spearman"]
    sl = s["slope_per_degree_north"]
    reg = s["regression_log_wavelength_north"]["coef"]
    lines = [
        "# Brain coral wavelength against latitude",
        "",
        "_Generated by `cellsize/analyze.py` from `cellsize/results/`. Edit the script, not this file._",
        "",
        (
            'The draft\'s Table 2 lists "mean cell size vs. latitude" as a test between the formation hypotheses. '
            "This measures it: the dominant wavelength of the brain coral pattern (ridge to ridge, one ridge plus one trough) "
            "in every HiRISE image people confirmed as brain coral, at full resolution, from 2D Fourier spectra."
        ),
        "",
        "## Result",
        "",
        (
            f"* **Wavelength:** median {w['median']} m over {w['n']} images (95% interval of the median {w['lo']}–{w['hi']} m); "
            f"10th–90th percentile of image medians {w['p10']}–{w['p90']} m. "
            f"{100 * s['share_images_5_15m']:.0f}% of images fall in 5–15 m and {100 * s['share_images_8_12m']:.0f}% in 8–12 m."
        ),
        (
            f"* **Against latitude:** Spearman ρ = {sp['lat']['rho']} (p {fmt_p(sp['lat']['p'])}, n = {sp['lat']['n']}); "
            f"30–50°N only ρ = {sp['lat_north_band']['rho']} (p {fmt_p(sp['lat_north_band']['p'])}); "
            f"Theil–Sen slope {sl['slope']} m per degree (95% {sl['lo']} to {sl['hi']})."
        ),
        (
            f"* **Held together (30–50°N, ln wavelength, per standard deviation):** latitude {reg['lat']['coef']} "
            f"({reg['lat']['lo']} to {reg['lat']['hi']}), elevation {reg['elev_m']['coef']} ({reg['elev_m']['lo']} to {reg['elev_m']['hi']}), "
            f"pixel scale {reg['pixel_m']['coef']} ({reg['pixel_m']['lo']} to {reg['pixel_m']['hi']}), "
            f"incidence {reg['incidence_deg']['coef']} ({reg['incidence_deg']['lo']} to {reg['incidence_deg']['hi']})."
        ),
        (
            f"* **Against elevation and ice:** elevation ρ = {sp['elev_m']['rho']} (p {fmt_p(sp['elev_m']['p'])}); "
            f"SWIM 0–1 m ρ = {sp['ci_0_1']['rho']} (p {fmt_p(sp['ci_0_1']['p'])}), 1–5 m ρ = {sp['ci_1_5']['rho']} "
            f"(p {fmt_p(sp['ci_1_5']['p'])}), >5 m ρ = {sp['ci_5']['rho']} (p {fmt_p(sp['ci_5']['p'])})."
        ),
        (
            f"* **Arcadia against the Mensae:** median difference {s['arcadia_vs_mensae']['diff_median']} m "
            f"(rank-sum p {fmt_p(s['arcadia_vs_mensae']['p'])}; n = {s['arcadia_vs_mensae']['n_a']} and {s['arcadia_vs_mensae']['n_b']})."
        ),
        (
            f"* **Within against between images:** {100 * s['between_image_share_of_variance']:.0f}% of the variance of ln wavelength "
            "over windows lies between images; the rest is within an image (several scales of the pattern side by side)."
        ),
        "",
        (
            f"* **Within the Mensae alone** (one region, so Arcadia's low, fine-scaled ground does not drive it): latitude ρ = {sp['lat_mensae']['rho']} "
            f"(p {fmt_p(sp['lat_mensae']['p'])}), elevation ρ = {sp['elev_mensae']['rho']} (p {fmt_p(sp['elev_mensae']['p'])}), "
            f"SWIM 0–1 m ρ = {sp['ci_0_1_mensae']['rho']} (p {fmt_p(sp['ci_0_1_mensae']['p'])})."
        ),
        "",
        (
            "Multiple tests: thirteen correlations are listed. After a Holm correction those below 0.05 are "
            + ", ".join(
                sp[k]["label"]
                for k, v in sorted(s["holm"].items(), key=lambda kv: kv[1])
                if v < 0.05
            )
            + "; latitude stays far from significant either way."
        ),
        "",
        "![Wavelength against latitude, elevation and SWIM ice (0–1 m)](../cellsize/figures/fig_cellsize_latitude.png)",
        "",
        "![Examples at the 10th, 50th and 90th percentile](../cellsize/figures/fig_cellsize_gallery.png)",
        "",
        "## Latitude bins",
        "",
        "| Latitude | Images | Median (m) | 95% interval |",
        "|---|---|---|---|",
    ]
    for b in s["latitude_bins"]:
        if b["n"]:
            lines.append(
                f"| {b['lat_lo']}–{b['lat_hi']}°N | {b['n']} | {b['median']} | {b['lo']}–{b['hi']} |"
            )
    lines += [
        "",
        "## Regions",
        "",
        "| Region | Images | Median (m) | 95% interval |",
        "|---|---|---|---|",
    ]
    for name, r in s["regions"].items():
        if r["n"]:
            lines.append(f"| {name} | {r['n']} | {r['median']} | {r['lo']}–{r['hi']} |")
    lines += [
        "",
        "## All correlations (image medians)",
        "",
        "| Against | ρ | p | n |",
        "|---|---|---|---|",
    ]
    for t in sp.values():
        lines.append(
            f"| {t['label']} | {t['rho']} | {fmt_p(t['p']).lstrip('= ')} | {t['n']} |"
        )
    im = s["images"]
    wn = s["windows"]
    lines += [
        "",
        "## Method",
        "",
        f"1. **Images.** The {im['confirmed']} images marked `vetted_yes` on the results map (`site/public/data/results.json`). "
        f"{im['with_windows']} had a classifier mask with at least one 2×2 block of brain coral tiles; skipped: "
        + (", ".join(f"{n} ({r})" for r, n in im["skipped"].items()) or "none")
        + ".",
        (
            "2. **Windows.** Up to 8 squares of 2×2 classifier tiles that are all brain coral, spread over the detection "
            "(`cellsize/windows.py`). Each is 1024×1024 pixels at full resolution: 256 m at 0.25 m/px, 512 m at 0.5 m/px."
        ),
        (
            "3. **Pixels.** Only the JPEG 2000 packets each window needs are downloaded from the PDS (`jp2_stream.build_region_codestream`, "
            "about 3 MB a window instead of the whole 0.3–2 GB file) and decoded with OpenJPEG. `tests/test_jp2_stream.py` checks that the "
            "pixels equal OpenJPEG's decode of the whole file in the same area, for five progression orders, both wavelet filters and an offset grid."
        ),
        (
            "4. **Spectrum.** Each window: best plane removed, Hann window, 2D FFT, power averaged in rings one fundamental wide. "
            "The background is a power law plus a white floor, fitted with every octave weighted the same and the bins above it left out "
            "(Perron et al. 2008). The wavelength is where the power stands highest above the background, between 2 and 40 m, refined with a "
            "parabola in log k. A ring counts when it is at least twice the background and six times the scatter expected in that bin."
        ),
        (
            f"5. **Image value.** The median over windows with a ring; images with fewer than {MIN_WINDOWS} such windows are left out "
            f"({im['too_few_rings']}). {wn['with_ring']} of {wn['valid']} complete windows had a ring ({100 * wn['ring_fraction']:.0f}%)."
        ),
        "",
        *controls_section(s),
        *dtm_section(s),
        *heave_section(s),
        *junction_section(s),
        *thin_crack_section(s),
        *ice_depth_section(s),
        "## Checks",
        "",
        "| Check | Reference | Result |",
        "|---|---|---|",
        "| Plane waves, 4–25 m, three directions | exact | within 2% (`test_plane_wave_exact`) |",
        "| Labyrinths from band-limited noise, 6–14 m, 0.25 and 0.5 m/px | wavelength by construction | median within 5% |",
        "| The same labyrinth as shaded relief on a red-noise surface, sun at 45° and 70° | by construction | within 8% |",
        "| Hexagonal cells, 12 m centre spacing | row spacing √3/2 × 12 m | within 4% |",
        "| Red-noise surfaces with no pattern | no ring | none found in 4 of 4 |",
        "| Region decode against whole-file decode | OpenJPEG | identical (`tests/test_jp2_stream.py`) |",
        (
            f"| By eye: {hc['n_windows']} random windows, ridges counted along the dominant direction on a 10 m grid over 200 m, before looking at the numbers | hand count | "
            f"{hc['n_rated']} rated ({hc['n_no_pattern']} showed no clear pattern); spectral wavelength / hand = {hc['wavelength_m']['median_ratio']} "
            f"(scatter {hc['wavelength_m']['scatter_pct']}%, r = {hc['wavelength_m']['r_log']}, {hc['wavelength_m']['within_25pct']} within 25%) |"
        ),
        f"| The same windows, peak of power minus background | hand count | {hc['excess_wavelength_m']['median_ratio']} (scatter {hc['excess_wavelength_m']['scatter_pct']}%): follows the coarser of two scales; not used |",
        f"| The same windows, autocorrelation | hand count | {hc['acf_wavelength_m']['median_ratio']} (scatter {hc['acf_wavelength_m']['scatter_pct']}%): a cross-check only |",
        (
            f"| {s['binned_to_05m']['n']} windows at 0.25 m/px measured again after reducing them to 0.5 m/px | same wavelength | "
            f"ratio {s['binned_to_05m']['median_ratio']}, {100 * s['binned_to_05m']['within_10pct']:.0f}% within 10%: the pixel scale does not move the number |"
        )
        if s.get("binned_to_05m")
        else "| Pixel scale | binned re-measure | not run (no thumbnails) |",
        (
            f"| All {s['resolution']['windows']} windows of {s['resolution']['images']} images at 0.25 m/px, read again from the PDS and averaged into 2×2 and 4×4 pixels "
            f"(`cellsize/resolution.py`) | same wavelength | ratio {s['resolution']['binned_0.5m']['median_ratio']:.3f} at 0.5 m "
            f"({s['resolution']['binned_0.5m']['p16']:.3f}–{s['resolution']['binned_0.5m']['p84']:.3f}, 16th–84th percentile) and "
            f"{s['resolution']['binned_1m']['median_ratio']:.3f} at 1 m ({s['resolution']['binned_1m']['p16']:.3f}–{s['resolution']['binned_1m']['p84']:.3f}); "
            f"no window lost its peak |"
        )
        if s.get("resolution")
        else "| Pixel scale from source pixels | `cellsize/resolution.py` | not run |",
        (
            f"| Images taken at 0.25 against 0.5 m/px | none if the scale does not matter | 0.25 m images {s['scale_025_vs_05']['diff_median']} m shorter "
            f"(p {fmt_p(s['scale_025_vs_05']['p'])}, n = {s['scale_025_vs_05']['n_a']} and {s['scale_025_vs_05']['n_b']}); since binning does not move the number, this is the ground the 0.5 m images saw |"
        ),
        "",
        "## What it means for the story",
        "",
        (
            '* **Table 2, "mean cell size vs. latitude": no trend.** Across the band the wavelength does not change with latitude '
            "(the slope's 95% interval includes zero, and latitude adds nothing once elevation and pixel scale are held). This is what the draft's footnote "
            "expected: the band is too narrow (most images within 35–45°N) to test a latitude dependence. A climate-controlled freeze–thaw depth that "
            "changed strongly over a few degrees is not seen; a weak one cannot be excluded."
        ),
        (
            "* **Elevation and shallow ice do correlate.** Brain coral is finer at low elevation and where SWIM finds ice within 1 m most consistent, and "
            "the correlation holds inside the Mensae alone. Arcadia, low and ice-rich, has the finest pattern (median about 16 m against 21 m). "
            "On Earth the spacing of sorted patterns grows with the depth of the layer that freezes and thaws (e.g. Kessler & Werner 2003), "
            "so a shallower ice table, and a thinner active layer above it, would give a finer pattern. That reading is a hypothesis these "
            "correlations are consistent with, not a result: elevation, ice and region move together here."
        ),
        (
            "* **The size the draft quotes is half of this.** 10 ± 2 m matches the classic fine brain coral and the cell interior, not the "
            "ridge-to-ridge spacing of most confirmed ground; the text should say which one it means."
        ),
        "",
        "## What the number is, and what it is not",
        "",
        (
            "* It is the ridge-to-ridge spacing, one ridge plus one trough. A cell interior is narrower: for the open-cell form the trough is "
            "roughly half the wavelength. Published sizes are of different things: Levy et al. (2009) describe cells about 10 m across with ridges "
            "about 2 m wide; Pearson et al. (2024) quote 5–15 m cells and the draft 10 ± 2 m. A wavelength of 20 m and a cell interior of 10 m can describe the same ground."
        ),
        (
            "* The windows hold more than one scale: by eye, classic fine brain coral reads 10–15 m, closed-cell mesas and coarse knobs 25–35 m, "
            "often within one image. The spectrum reports the scale that stands out most in each 256 m window."
        ),
        (
            f"* Illumination: the image is mostly shading, so ridges facing the sun stand out. The median angle between the wave vector and the sun's "
            f"direction is {s['orientation_minus_sun_deg']['median_abs']}° (45° if unrelated). The anisotropy (median {s['anisotropy_median']}) is therefore partly lighting; "
            "the wavelength is not, within the 8% of the shaded-relief test."
        ),
        "",
        "## Not validated",
        "",
        (
            "* Heights were measured at the 11 HiRISE DTM sites only, at 1 m posts; the DTM smooths below about 3 m, so on fine cells it reads the "
            "wavelength long and the relief low."
        ),
        (
            "* The classifier mask chooses the windows. Its tiles include some non-brain-coral ground (two of the hand-checked windows showed no clear pattern; "
            f"their peak ratios were {hc['no_pattern_ratio']}), so a few windows measure the surroundings."
        ),
        "* Open and closed cells were not separated, so the draft's prediction that rock concentration differs between them is not tested here.",
        (
            "* The hand check was done by the AI assistant (Claude) that wrote this analysis, counting ridges on rendered windows before looking at "
            "the computed numbers; it is not a geologist's mapping. A check by a team member on the same windows (`cellsize/data/hand_check.csv`) is the next step."
        ),
        (
            "* The ring test (at least twice the background, six times the expected scatter) passes in almost every window, on brain coral and beside it. "
            "It shows that the spectrum has a peak, not that the window is brain coral; the controls above show what is specific (the 20 m scale and a "
            "stronger peak), and rejected look-alikes share both, so the number measures the texture, not the identification."
        ),
        (
            "* SWIM's ice consistency is a regional map (tens of km); its values here are few and repeated. Elevation, SWIM and region are correlated with "
            "one another, so which of them matters cannot be separated with these images."
        ),
        "",
        "## Reproduce",
        "",
        "```",
        "pip install glymur pillow numpy pandas matplotlib",
        "python cellsize/survey.py --workers 4      # about 15 minutes, 1.5 GB downloaded",
        "python cellsize/analyze.py",
        "pytest tests/test_cellsize.py tests/test_jp2_stream.py -v",
        "```",
        "",
        "## References",
        "",
        '* Levy, J. S., Head, J. W., Marchant, D. R. (2009). Concentric crater fill in Utopia Planitia: history and interaction between glacial "brain terrain" and periglacial mantle processes. Icarus 202, 462–476. doi:10.1016/j.icarus.2009.02.018',
        "* Mangold, N. (2003). Geomorphic analysis of lobate debris aprons on Mars at Mars Orbiter Camera scale: evidence for ice sublimation initiated by fractures. JGR 108(E4), 8021. doi:10.1029/2002JE001885",
        "* McEwen, A. S., et al. (2007). Mars Reconnaissance Orbiter's High Resolution Imaging Science Experiment (HiRISE). JGR 112, E05S02. doi:10.1029/2005JE002605",
        "* Morgan, G. A., et al. (2021). Availability of subsurface water-ice resources in the northern mid-latitudes of Mars. Nature Astronomy 5, 230–236. doi:10.1038/s41550-020-01290-z",
        "* Pearson, K. A., et al. (2024). Mapping brain terrain on Mars with neural networks. arXiv:2311.12292",
        "* Perron, J. T., Kirchner, J. W., Dietrich, W. E. (2008). Spectral signatures of characteristic spatial scales and nonfractal structure in landscapes. JGR 113, F04003. doi:10.1029/2007JF000866",
        "* Kessler, M. A., Werner, B. T. (2003). Self-organization of sorted patterned ground. Science 299, 380–383. doi:10.1126/science.1077309",
        "* Smith, D. E., et al. (2001). Mars Orbiter Laser Altimeter: experiment summary after the first year of global mapping of Mars. JGR 106(E10), 23689–23722. doi:10.1029/2000JE001364",
        "",
    ]
    path.write_text("\n".join(lines))


WEB_KEYS = ("lat", "elev_m", "ci_0_1", "slope_deg_2km", "pixel_m", "incidence_deg")


def web_export(img: pd.DataFrame, win: pd.DataFrame, s: dict, path: Path) -> None:  # type: ignore[type-arg]
    """The site's Cell size page (#/analyze/cells): per-image values and the summary, nothing new."""
    m = img[img["measured"]]

    def num(v: object, nd: int = 3) -> float | None:
        x = float(v)  # type: ignore[arg-type]
        return round(x, nd) if math.isfinite(x) else None

    images = [
        {
            "id": r.id,
            "lat": num(r.lat),
            "lon": num(r.lon360),
            "region": r.region,
            "wavelength_m": num(r.wavelength_m, 2),
            "q25": num(r.wavelength_q25, 2),
            "q75": num(r.wavelength_q75, 2),
            "windows": int(r.n_ring),
            "elev_m": num(r.elev_m, 0),
            "ci_0_1": num(r.ci_0_1),
            "slope_deg_2km": num(r.slope_deg_2km, 2),
            "pixel_m": num(r.pixel_m, 2),
            "incidence_deg": num(r.incidence_deg, 1),
        }
        for r in m.itertuples()
    ]
    good = win[win["significant"]]
    out = {
        "source": "cellsize/analyze.py (docs/CELLSIZE.md)",
        "images": images,
        "window_wavelengths": [round(float(v), 2) for v in good["wavelength_m"]],
        "summary": {
            k: s.get(k)
            for k in (
                "images",
                "windows",
                "wavelength_images",
                "spearman",
                "holm",
                "regions",
                "arcadia_vs_mensae",
                "hand_check",
                "controls",
                "dtm",
                "binned_to_05m",
                "anisotropy_median",
                "heave",
            )
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, separators=(",", ":"), default=float))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--results", type=Path, default=HERE / "results")
    ap.add_argument(
        "--heave",
        type=Path,
        default=ROOT / "site" / "public" / "data" / "heave" / "observables.json",
        help="the frost heave model's observables (skipped when missing)",
    )
    args = ap.parse_args()
    if not (args.results / "windows.csv").exists():
        ap.error(
            f"{args.results / 'windows.csv'} not found: run cellsize/survey.py first"
        )
    win, skipped, env = load(args.results)
    img = per_image(win, env)
    img.to_csv(args.results / "images.csv", index=False)
    s = summarise(win, skipped, img)
    s["controls"] = controls(args.results)
    dtm = args.results / "dtm_summary.json"
    s["dtm"] = json.loads(dtm.read_text()) if dtm.exists() else None
    ipath = args.results / "ice_depth_summary.json"
    s["ice_depth"] = json.loads(ipath.read_text()) if ipath.exists() else None
    tpath = args.results / "thin_cracks_summary.json"
    s["thin_cracks"] = json.loads(tpath.read_text()) if tpath.exists() else None
    jpath = args.results / "junctions_summary.json"
    s["junctions"] = json.loads(jpath.read_text()) if jpath.exists() else None
    s["heave"] = (
        heave_comparison(json.loads(args.heave.read_text()), win, s)
        if args.heave.exists()
        else None
    )
    # The thumbnails are not committed: without them keep the last run's thumbnail check.
    old = args.results / "summary.json"
    s["binned_to_05m"] = binned_check(win, args.results / "thumbs") or (
        json.loads(old.read_text()).get("binned_to_05m") if old.exists() else None
    )
    res_json = args.results / "resolution.json"
    # From cellsize/resolution.py, which reads the source pixels again.
    if res_json.exists():
        s["resolution"] = json.loads(res_json.read_text())
    (args.results / "summary.json").write_text(json.dumps(s, indent=1, default=float))
    figures(img, win, s, HERE / "figures", args.results / "thumbs")
    write_doc(s, ROOT / "docs" / "CELLSIZE.md")
    web_export(img, win, s, ROOT / "site" / "public" / "data" / "cellsize.json")
    print(
        json.dumps(
            {
                k: s[k]
                for k in (
                    "images",
                    "windows",
                    "wavelength_images",
                    "slope_per_degree_north",
                )
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
