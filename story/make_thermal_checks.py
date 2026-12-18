"""Thermal checks for the site: control sites, the model's ice signature, and per-image inertia contrasts.

Reads results of the Mars-Liquid-Water-Climatology repository (``--climate``, default the sibling checkout):
  data/results/thermal_controls.json        scripts/thermal_controls.py (landing sites, Phoenix, polar ice,
                                            Dundas et al. 2021 craters and scarps)
  data/results/ice_signature.json           scripts/ice_signature.py (apparent inertia against ice depth)
  data/results/terrain_ti_inside_outside.csv and terrain_ti_candidates.csv  scripts/terrain_thermal.py
  data/sites/candidate_sites.csv            scripts/export_candidates.py (candidate strength)
  data/results/season_signature_candidates.json  scripts/season_signature.py on candidates (optional)

Writes site/public/data/thermal_checks.json, read by the Explore map (dots coloured by contrast) and the
"What sets it apart" page (Checking the thermal maps).

Usage:
  python story/make_thermal_checks.py --climate ../Mars-Liquid-Water-Climatology
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site" / "public" / "data" / "thermal_checks.json"


def _read(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def contrast_points(
    vetted: list[dict[str, str]],
    candidates: list[dict[str, str]],
    strength: dict[str, str],
) -> dict[str, list[Any]]:
    """One entry per image: relative THEMIS inertia contrast, brain coral tiles minus the rest of the image.

    Columns as arrays (compact JSON). Rows without a finite contrast or with no inertia outside are dropped;
    an image measured both as vetted and as a candidate keeps the vetted row."""
    out: dict[str, list[Any]] = {
        k: [] for k in ("id", "lat", "lon", "group", "rel", "diff")
    }
    seen: set[str] = set()
    for rows, vetted_rows in ((vetted, True), (candidates, False)):
        for r in rows:
            try:
                diff, other = float(r["difference"]), float(r["ti_other"])
                lat, lon = float(r["lat"]), float(r["lon"])
            except (KeyError, ValueError):
                continue
            if (
                not (math.isfinite(diff) and math.isfinite(other) and other > 0)
                or r["name"] in seen
            ):
                continue
            if not (-90 <= lat <= 90):
                raise ValueError(f"{r['name']}: latitude {lat} out of range")
            seen.add(r["name"])
            v = r.get("vetting", "")
            if vetted_rows:
                group = {"yes": "confirmed", "maybe": "maybe", "no": "rejected"}.get(v)
            else:
                group = f"candidate {strength.get(r['name'], 'unknown')}"
            if group is None:
                continue
            out["id"].append(r["name"].removesuffix("_RED"))
            out["lat"].append(round(lat, 4))
            out["lon"].append(round(((lon + 180) % 360) - 180, 4))
            out["group"].append(group)
            out["rel"].append(round(diff / other, 4))
            out["diff"].append(round(diff, 1))
    return out


def summarize_groups(points: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Median relative contrast and share lower per group and hemisphere."""
    rows = []
    groups = sorted(set(points["group"]))
    for g in groups:
        for hemi, sign in (("north", 1), ("south", -1)):
            rel = sorted(
                r
                for r, gg, lat in zip(
                    points["rel"], points["group"], points["lat"], strict=True
                )
                if gg == g and sign * lat > 0
            )
            if not rel:
                continue
            n = len(rel)
            med = rel[n // 2] if n % 2 else 0.5 * (rel[n // 2 - 1] + rel[n // 2])
            rows.append(
                {
                    "group": g,
                    "hemisphere": hemi,
                    "n": n,
                    "median_rel": round(med, 4),
                    "share_lower": round(sum(r < 0 for r in rel) / n, 3),
                }
            )
    return rows


LOCATION_DEG = 0.1  # about 6 km: repeat images of one place fall in one cell


def _median(v: list[float]) -> float:
    w = sorted(v)
    m = len(w)
    return w[m // 2] if m % 2 else 0.5 * (w[m // 2 - 1] + w[m // 2])


def _spearman(
    x: list[float], y: list[float], n_perm: int = 5000, seed: int = 0
) -> tuple[float, float]:
    """Spearman's rank correlation and its two-sided permutation p-value (no ties correction needed here)."""
    import numpy as np

    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    hits = sum(
        abs(np.corrcoef(rx, rng.permutation(ry))[0, 1]) >= abs(rho) - 1e-12
        for _ in range(n_perm)
    )
    return rho, (hits + 1) / (n_perm + 1)


def contrast_by_latitude(
    points: dict[str, list[Any]], width: float = 5.0, min_n: int = 5
) -> list[dict[str, Any]]:
    """Median relative contrast in latitude bins (|lat|, per hemisphere) for confirmed images and candidates,
    with Spearman's correlation of contrast against |lat|.

    Repeat images of one place (HiRISE monitors some slopes dozens of times) would count that place many
    times, so images are first joined into locations (``LOCATION_DEG`` cells) and each location gives one
    value, the median of its images."""
    groups = {
        "confirmed": lambda g: g == "confirmed",
        "candidate strong": lambda g: g == "candidate strong",
        "candidates (all)": lambda g: g.startswith("candidate"),
    }
    out = []
    for name, keep in groups.items():
        for hemi, sign in (("north", 1), ("south", -1)):
            cells: dict[tuple[int, int], list[tuple[float, float]]] = {}
            for lat, lon, r, g in zip(
                points["lat"],
                points["lon"],
                points["rel"],
                points["group"],
                strict=True,
            ):
                if keep(g) and sign * lat > 0:
                    key = (round(lat / LOCATION_DEG), round(lon / LOCATION_DEG))
                    cells.setdefault(key, []).append((abs(lat), r))
            sel = [
                (sum(a for a, _ in v) / len(v), _median([r for _, r in v]))
                for v in cells.values()
            ]
            if len(sel) < max(min_n, 4):
                continue
            bins = []
            for lat0 in sorted({int(a // width * width) for a, _ in sel}):
                v = [r for a, r in sel if lat0 <= a < lat0 + width]
                if len(v) >= min_n:
                    bins.append(
                        {"lat0": lat0, "n": len(v), "median_rel": round(_median(v), 4)}
                    )
            rho, p = _spearman([a for a, _ in sel], [r for _, r in sel])
            out.append(
                {
                    "group": name,
                    "hemisphere": hemi,
                    "n_locations": len(sel),
                    "spearman": round(rho, 3),
                    "p": round(p, 4),
                    "bins": bins,
                }
            )
    return out


def _finite(x: Any) -> Any:
    """Non-finite numbers become null, so the file is valid JSON for the browser."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_finite(v) for v in x]
    return x


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--climate", type=Path, default=ROOT.parent / "Mars-Liquid-Water-Climatology"
    )
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    res = args.climate / "data" / "results"
    need = [
        "thermal_controls.json",
        "ice_signature.json",
        "terrain_ti_inside_outside.csv",
        "terrain_ti_candidates.csv",
    ]
    missing = [n for n in need if not (res / n).exists()]
    if missing:
        raise SystemExit(
            f"{res}: missing {', '.join(missing)} (run the climate repository's scripts, docs/REPRODUCE.md)"
        )
    strength = {
        r["name"]: r["strength"]
        for r in _read(args.climate / "data" / "sites" / "candidate_sites.csv")
    }
    points = contrast_points(
        _read(res / "terrain_ti_inside_outside.csv"),
        _read(res / "terrain_ti_candidates.csv"),
        strength,
    )
    try:
        commit = subprocess.run(
            ["git", "-C", str(args.climate), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    out: dict[str, Any] = {
        "generated_by": "story/make_thermal_checks.py",
        "climate_commit": commit,
        "controls": json.loads((res / "thermal_controls.json").read_text()),
        "ice_signature": json.loads((res / "ice_signature.json").read_text()),
        "contrast": points,
        "contrast_groups": summarize_groups(points),
        "contrast_by_latitude": contrast_by_latitude(points),
    }
    seasons = res / "season_signature_candidates.json"
    if seasons.exists():
        out["candidate_seasons"] = json.loads(seasons.read_text())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(_finite(out), separators=(",", ":"), allow_nan=False)
    )
    print(f"wrote {args.out} ({len(points['id'])} images, climate commit {commit})")


if __name__ == "__main__":
    main()
