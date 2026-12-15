"""Publication figures for the brain coral story, with each figure's numbers as CSV beside it.

Reads site/public/data/story.json (from make_story.py), site/public/data/results.json and,
for the map's shading, the MOLA grid of Mars-Liquid-Water-Climatology. Writes PNG (300 dpi,
2160 px wide), PDF and CSV per figure into story/figures/. Needs matplotlib.

    python story/make_figures.py --climate ../Mars-Liquid-Water-Climatology
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from make_story import TIERS, VETTED_WEIGHT, load_images, tier_of

ROOT = Path(__file__).resolve().parents[1]
STORY = ROOT / "site" / "public" / "data" / "story.json"
OUT = ROOT / "story" / "figures"

# Categorical slots of the validated reference palette (light mode), in fixed order.
NORTH = "#257de0"
SOUTH = "#f47230"
THIRD = "#00b894"
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
WIDTH_IN = 7.2
DPI = 300

MAP_CLASSES = {
    "Brain coral (vetted)": (NORTH, 9, 3),
    "Possible (vetted)": (THIRD, 9, 3),
    "Not brain coral (vetted)": (INK, 9, 2),
    "Candidate, not vetted": (SOUTH, 2.5, 1),
    "Searched, no segmented area": ("#b3b3b3", 0.6, 0),
}

FACTOR_CLASSES = {
    "ci_1_5": ["< 0.1", "0.1–0.3", "0.3–0.5", "> 0.5"],
    "ci_0_1": ["< 0.1", "0.1–0.3", "0.3–0.5", "> 0.5"],
    "slope_deg_2km": ["< 0.5", "0.5–1", "1–2", "> 2"],
    "elev_m": ["< −4", "−4 to −3", "−3 to −2", "−2 to −1", "−1 to 0", "0 to 2", "> 2"],
}
FACTOR_AXES = {
    "ci_1_5": "SWIM ice consistency, 1–5 m",
    "ci_0_1": "SWIM ice consistency, 0–1 m",
    "slope_deg_2km": "MOLA slope over 2 km (°)",
    "elev_m": "MOLA elevation (km)",
}
MIN_CLASS_IMAGES = 30


# ---------------------------------------------------------------- tables (tested)


def latitude_table(story: dict[str, Any]) -> pd.DataFrame:
    """Detection rate and model per latitude bin."""
    return pd.DataFrame(
        {
            "lat_lo_deg": [r["lo"] for r in story["latitude"]["rows"]],
            "lat_hi_deg": [r["hi"] for r in story["latitude"]["rows"]],
            "n_images": [r["n"] for r in story["latitude"]["rows"]],
            "rate": [r["rate"] for r in story["latitude"]["rows"]],
            "rate_err": [r["err"] for r in story["latitude"]["rows"]],
            "model_thaw_share_20myr": [
                r["thaw_share_20myr"] for r in story["latitude"]["rows"]
            ],
            "model_ice_table_today_m": [
                r["ice_table_today_m"] for r in story["latitude"]["rows"]
            ],
        }
    )


def factor_table(story: dict[str, Any]) -> pd.DataFrame:
    """Rate per class of each factor inside the 30–50° band, and its ratio to the band's rate."""
    rows = []
    for hemi in ("N", "S"):
        band = story["factors"][hemi]["band_rate"]
        for factor, labels in FACTOR_CLASSES.items():
            for label, r in zip(
                labels, story["factors"][hemi][factor]["rows"], strict=True
            ):
                rows.append(
                    {
                        "hemisphere": hemi,
                        "factor": factor,
                        "class": label,
                        "lo": r["lo"],
                        "hi": r["hi"],
                        "n_images": r["n"],
                        "rate": r["rate"],
                        "rate_err": r["err"],
                        "ratio_to_band": r["rate"] / band if band else np.nan,
                        "ratio_err": r["err"] / band if band else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def timeline_table(story: dict[str, Any]) -> pd.DataFrame:
    """Obliquity and the model's active share of each band, per 250 kyr step, oldest first."""
    t = story["timeline"]
    out = pd.DataFrame(
        {
            "t_ma": np.asarray(t["t_kyr"], dtype=float) / 1000.0,
            "obliquity_mean_deg": t["obliquity"],
            "active_share_N": t["N"],
            "active_share_S": t["S"],
            "active_share_N_smoothed": t["smoothed"]["N"],
            "active_share_S_smoothed": t["smoothed"]["S"],
        }
    )
    return out.sort_values("t_ma").reset_index(drop=True)


def ages_table(story: dict[str, Any]) -> pd.DataFrame:
    """Morgan et al. (2025) fresh-crater ages."""
    return pd.DataFrame(story["morgan2025_fresh"])


def map_class(status: str, coverage: float) -> str:
    """Legend class of an image on the map: people's vetting first, then the segmentation tier."""
    if status == "vetted_yes":
        return "Brain coral (vetted)"
    if status == "vetted_maybe":
        return "Possible (vetted)"
    if status == "vetted_no":
        return "Not brain coral (vetted)"
    return (
        "Candidate, not vetted"
        if tier_of(coverage) in TIERS
        else "Searched, no segmented area"
    )


# ---------------------------------------------------------------- drawing


def _style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK,
            "axes.titlesize": 9,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _save(fig: Any, name: str, table: pd.DataFrame) -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [OUT / f"{name}.png", OUT / f"{name}.pdf", OUT / f"{name}.csv"]
    fig.savefig(paths[0], dpi=DPI)
    fig.savefig(paths[1])
    table.to_csv(paths[2], index=False, float_format="%.6g")
    return paths


def _panel_label(ax: Any, letter: str) -> None:
    ax.text(
        -0.08,
        1.04,
        letter,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="bottom",
    )


def figure_map(
    images: pd.DataFrame, mola: dict[str, np.ndarray], story: dict[str, Any]
) -> list[Path]:
    import matplotlib.pyplot as plt

    df = images.copy()
    df["lon_e"] = df["lon"] % 360.0
    df["class"] = [
        map_class(s, c) for s, c in zip(df["status"], df["coverage"], strict=True)
    ]
    elev = mola["elevation"] / 1000.0
    lat, lon = mola["lat"], mola["lon"] % 360.0
    order = np.argsort(lon)
    elev, lon = elev[:, order], lon[order]

    fig = plt.figure(figsize=(WIDTH_IN, 6.6), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.05])
    fig.suptitle(
        "Brain coral terrain in the HiRISE archive", fontweight="bold", fontsize=10
    )
    band = story["latitude"]["observed_band"]
    for k, (ax_extent, letter) in enumerate(
        [((0, 360, -65, 65), "a"), ((0, 80, 28, 52), "b")]
    ):
        ax = fig.add_subplot(gs[k])
        x0, x1, y0, y1 = ax_extent
        ax.imshow(
            elev,
            extent=(lon[0], lon[-1], lat.min(), lat.max()),
            origin="lower" if lat[0] < lat[-1] else "upper",
            cmap="Greys",
            vmin=-8,
            vmax=12,
            alpha=0.55,
            aspect="auto",
            interpolation="bilinear",
        )
        for name, (colour, size, z) in reversed(MAP_CLASSES.items()):
            d = df[df["class"] == name]
            marker = "x" if name.startswith("Not") else "o"
            ax.scatter(
                d["lon_e"],
                d["lat"],
                s=size if k == 0 else size * 2,
                c=colour,
                marker=marker,
                linewidths=0.6 if marker == "x" else 0.3,
                edgecolors=("white" if size > 3 else "none") if marker == "o" else None,
                zorder=z + 2,
                label=f"{name} ({len(d):,})",
                rasterized=True,
            )
        if k == 0:
            for lo, hi in band.values():
                ax.axhspan(lo, hi, color=NORTH, alpha=0.08, zorder=1, lw=0)
            ax.add_patch(
                plt.Rectangle((0, 28), 80, 24, fill=False, ec=INK, lw=0.8, zorder=6)
            )
            ax.text(81, 52, "b", fontsize=8, fontweight="bold", va="top")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°)")
        ax.grid(False)
        _panel_label(ax, letter)
        if k == 0:
            ax.set_title(
                "Half-maximum bands of the detection rate shaded; grey shading is MOLA elevation, darker is higher",
                loc="left",
                fontweight="normal",
                fontsize=8,
                color=INK2,
            )
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.2),
                ncol=3,
                fontsize=7,
                markerscale=2.5,
                handletextpad=0.3,
                columnspacing=1.2,
            )
    table = df[["id", "lat", "lon_e", "status", "coverage", "class"]].rename(
        columns={"lat": "lat_deg", "lon_e": "lon_deg_e", "coverage": "segmented_pct"}
    )
    paths = _save(fig, "fig1_map", table)
    plt.close(fig)
    return paths


def figure_latitude(story: dict[str, Any]) -> list[Path]:
    import matplotlib.pyplot as plt

    t = latitude_table(story)
    mid = (t["lat_lo_deg"] + t["lat_hi_deg"]) / 2
    colours = np.where(mid > 0, NORTH, SOUTH)
    fig, (a, b) = plt.subplots(
        2, 1, figsize=(WIDTH_IN, 5.2), sharex=True, layout="constrained"
    )
    fig.suptitle(
        "Brain coral against latitude: detections and the thermal model",
        fontweight="bold",
        fontsize=10,
    )
    a.bar(mid, t["rate"] * 100, width=2.2, color=colours, zorder=2)
    a.errorbar(
        mid,
        t["rate"] * 100,
        yerr=t["rate_err"] * 100,
        fmt="none",
        ecolor=INK,
        elinewidth=0.7,
        zorder=3,
    )
    for lo, hi in story["latitude"]["observed_band"].values():
        a.axvspan(lo, hi, color=GRID, zorder=0, lw=0)
    a.set_ylabel("Images with brain coral (%)")
    a.set_title(
        "Share of searched HiRISE images per 2.5°, ±1σ; grey: half-maximum band",
        loc="left",
        fontweight="normal",
        fontsize=8,
        color=INK2,
    )
    a.text(
        0.99,
        0.92,
        "north",
        color=NORTH,
        transform=a.transAxes,
        ha="right",
        fontweight="bold",
    )
    a.text(
        0.01,
        0.92,
        "south",
        color=SOUTH,
        transform=a.transAxes,
        ha="left",
        fontweight="bold",
    )
    _panel_label(a, "a")

    b.plot(
        mid,
        t["model_thaw_share_20myr"] * 100,
        color=INK,
        lw=1.6,
        marker="o",
        ms=3,
        zorder=3,
    )
    stable = t["model_ice_table_today_m"].notna()
    for x, s in zip(mid, stable, strict=True):
        if s:
            b.axvspan(x - 1.25, x + 1.25, color="#d6e6f8", lw=0, zorder=0)
    for hemi, sign in (("N", 1), ("S", -1)):
        edge = story["latitude"]["model_edges"][hemi]["past_thaw_edge"]
        b.axvline(sign * edge, color=INK2, ls="--", lw=0.8)
        b.text(
            sign * edge,
            2,
            f" {edge:.1f}°{hemi}",
            color=INK2,
            fontsize=7,
            ha="left" if sign > 0 else "right",
        )
    b.set_ylabel("Time ice within 1 m\nwarms past 250 K (%)")
    b.set_xlabel("Latitude (°)")
    b.set_title(
        "Model, last 20 Myr (Laskar et al. 2004 orbits); blue: ice stable in the top metre today; "
        "dashed: half-plateau edge",
        loc="left",
        fontweight="normal",
        fontsize=8,
        color=INK2,
    )
    b.set_xlim(-60, 60)
    _panel_label(b, "b")
    paths = _save(fig, "fig2_latitude", t)
    plt.close(fig)
    return paths


def figure_factors(story: dict[str, Any]) -> list[Path]:
    import matplotlib.pyplot as plt

    t = factor_table(story)
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 5.6), layout="constrained")
    fig.suptitle(
        "What sets the rate inside the 30–50° bands", fontweight="bold", fontsize=10
    )
    for ax, (factor, letter) in zip(
        axes.flat, zip(FACTOR_CLASSES, "abcd", strict=True), strict=True
    ):
        labels = FACTOR_CLASSES[factor]
        x = np.arange(len(labels))
        for k, (hemi, colour) in enumerate((("N", NORTH), ("S", SOUTH))):
            d = t[(t["hemisphere"] == hemi) & (t["factor"] == factor)].reset_index(
                drop=True
            )
            keep = d["n_images"] >= MIN_CLASS_IMAGES
            xs = x[keep.to_numpy()] + (k - 0.5) * 0.38
            ax.bar(
                xs,
                d.loc[keep, "ratio_to_band"],
                width=0.36,
                color=colour,
                zorder=2,
                label="north" if hemi == "N" else "south",
            )
            ax.errorbar(
                xs,
                d.loc[keep, "ratio_to_band"],
                yerr=d.loc[keep, "ratio_err"],
                fmt="none",
                ecolor=INK,
                elinewidth=0.7,
                zorder=3,
            )
        ax.axhline(1.0, color=INK2, lw=0.8, ls="--", zorder=1)
        ax.set_xticks(x, labels, fontsize=7, rotation=30 if len(labels) > 4 else 0)
        ax.set_xlabel(FACTOR_AXES[factor])
        ax.set_ylabel("Rate ÷ band average")
        ax.grid(axis="x", visible=False)
        _panel_label(ax, letter)
    axes[0, 0].legend(loc="upper left")
    axes[0, 0].set_title(
        f"Rate per class ÷ 30–50° rate, ±1σ; classes of {MIN_CLASS_IMAGES}+ images",
        loc="left",
        fontweight="normal",
        fontsize=7,
        color=INK2,
    )
    paths = _save(fig, "fig3_factors", t)
    plt.close(fig)
    return paths


def figure_timeline(story: dict[str, Any]) -> list[Path]:
    import matplotlib.pyplot as plt

    t = timeline_table(story)
    ages = ages_table(story)
    young = (
        ages[(ages["fit"] == 1) & (ages["age_ma"] <= 20)]
        .sort_values("age_ma")
        .reset_index(drop=True)
    )
    x = -t["t_ma"]
    fig, (a, b, c) = plt.subplots(
        3,
        1,
        figsize=(WIDTH_IN, 6.4),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [1, 1, 0.75]},
    )
    fig.suptitle(
        "When brain coral was last active: orbit, model and crater ages",
        fontweight="bold",
        fontsize=10,
    )
    a.step(x, t["obliquity_mean_deg"], where="mid", color=INK, lw=1.2)
    thr = story["ice_40N_min_obliquity"]
    if thr is not None:
        a.axhline(thr, color=INK2, ls="--", lw=0.8)
        a.text(
            19.9,
            thr + 0.4,
            f"{thr:.1f}°: buried ice stable at 40°N, −3 km",
            color=INK2,
            fontsize=7,
        )
    a.set_ylabel("Obliquity, 250 kyr mean (°)")
    _panel_label(a, "a")

    for hemi, colour in (("N", NORTH), ("S", SOUTH)):
        b.plot(
            x,
            t[f"active_share_{hemi}_smoothed"] * 100,
            color=colour,
            lw=1.6,
            label="northern band" if hemi == "N" else "southern band",
        )
    b.axhline(5, color=INK2, ls="--", lw=0.8)
    end = story["model_end_of_thaw_kyr"]["N"]
    if end is not None:
        for ax in (a, b, c):
            ax.axvline(-end / 1000, color=INK2, ls=":", lw=0.8)
        b.text(
            -end / 1000 + 0.15,
            20,
            f"model's last thaw\n{-end / 1000:.1f} Ma",
            color=INK2,
            fontsize=7,
            ha="right",
        )
    b.set_ylabel("Band thawing\n(% of latitudes, 1 Myr mean)")
    b.legend(loc="upper right")
    _panel_label(b, "b")

    ys = np.arange(len(young))
    c.errorbar(
        young["age_ma"],
        ys,
        xerr=young["age_err_ma"],
        fmt="o",
        color=INK,
        ms=4,
        elinewidth=1,
        capsize=2,
    )
    c.set_yticks(
        ys, [f"{r.landform}, {r.region}" for r in young.itertuples()], fontsize=7
    )
    c.set_ylim(-0.7, len(young) - 0.3)
    c.set_xlabel("Time before present (Myr)")
    c.set_title(
        "Fresh-crater retention ages, Morgan et al. (2025)",
        loc="left",
        fontweight="normal",
        fontsize=8,
        color=INK2,
    )
    c.grid(axis="y", visible=False)
    c.set_xlim(20, 0)
    _panel_label(c, "c")
    table = t.merge(young.assign(t_ma=-young["age_ma"]), on="t_ma", how="outer")
    paths = _save(fig, "fig4_timeline", table.sort_values("t_ma"))
    plt.close(fig)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--climate",
        type=Path,
        default=ROOT.parent / "Mars-Liquid-Water-Climatology",
        help="checkout of Mars-Liquid-Water-Climatology (for the MOLA shading)",
    )
    args = ap.parse_args()
    mola_path = args.climate / "data" / "results" / "mola_elevation_0p5deg.npz"
    if not mola_path.is_file():
        raise SystemExit(f"MOLA grid not found: {mola_path} (pass --climate)")
    _style()
    with STORY.open() as f:
        story = json.load(f)
    images = load_images()
    if not set(images["status"]) <= set(VETTED_WEIGHT) | {"searched", "flagged"}:
        raise SystemExit("results.json has statuses this script does not know")
    with np.load(mola_path) as m:
        mola = {k: m[k] for k in ("elevation", "lat", "lon")}
    written = (
        figure_map(images, mola, story)
        + figure_latitude(story)
        + figure_factors(story)
        + figure_timeline(story)
    )
    for p in written:
        print(p.relative_to(ROOT))


if __name__ == "__main__":
    main()
