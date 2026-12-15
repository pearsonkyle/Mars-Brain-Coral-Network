"""Latitude statistics of brain terrain detections, normalised by HiRISE coverage."""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# A pipeline detection with at least this fraction of the image segmented as brain
# terrain is treated as a strong candidate (same split as plot_map.py).
STRONG_SEGMENTATION_PERCENT = 0.5
WEAK_SEGMENTATION_PERCENT = 0.05


# HiRISE target titles that name a glacial host landform (LVF, CCF, LDA and related viscous-flow
# features).  A proxy until a mapped landform layer is available; titles that name brain terrain
# itself are excluded so the mask is not defined by the detections.
_GLACIAL_HOST = re.compile(
    r"lineated|valley fill|valley floor material|debris apron|\bapron|crater fill|concentric|glacier|"
    r"viscous flow|tongue-shaped|flow-like|fretted|deuteronilus|protonilus|nilosyrtis|mamers|"
    r"\blda\b|\blvf\b|\bccf\b",
    re.IGNORECASE,
)
_EXCLUDE_HOST = re.compile(r"brain|aeolis", re.IGNORECASE)


def is_glacial_host(title: str) -> bool:
    """True when a HiRISE image title names an LVF / CCF / LDA-type glacial host landform."""
    return bool(_GLACIAL_HOST.search(title)) and not _EXCLUDE_HOST.search(title)


def classify_detection(comment: str) -> str:
    """Map a free-text vetting comment from the assessment table to a label."""
    text = comment.strip().lower()
    if not text:
        return "unvetted"
    if text.startswith(("yes", "partially")):
        return "confirmed"
    if text.startswith("maybe"):
        return "maybe"
    return "rejected"


def wilson_interval(k: NDArray[np.float64], n: NDArray[np.float64], z: float = 1.0) -> tuple[NDArray, NDArray]:
    """Wilson score interval for a binomial fraction (``z=1`` gives ~68%)."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        den = 1 + z**2 / n
        centre = (p + z**2 / (2 * n)) / den
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return centre - half, centre + half


def latitude_rate(
    searched_lat: NDArray[np.float64], detected_lat: NDArray[np.float64], edges: NDArray[np.float64]
) -> dict[str, NDArray[np.float64]]:
    """Fraction of searched images that contain a detection, per latitude bin."""
    n_s, _ = np.histogram(searched_lat, bins=edges)
    n_d, _ = np.histogram(detected_lat, bins=edges)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(n_s > 0, n_d / np.maximum(n_s, 1), np.nan)
    lo, hi = wilson_interval(n_d, n_s)
    centres = 0.5 * (edges[:-1] + edges[1:])
    return {"lat": centres, "n_searched": n_s, "n_detected": n_d, "rate": rate, "lo": lo, "hi": hi}


@dataclass
class DetectionCatalog:
    """All searched HiRISE images and the subset the pipeline flagged."""

    searched_lat: NDArray[np.float64]
    searched_lon: NDArray[np.float64]
    searched_glacial: NDArray[np.bool_]  # title names a glacial host landform
    flagged_lat: NDArray[np.float64]
    flagged_lon: NDArray[np.float64]
    flagged_percent: NDArray[np.float64]
    flagged_name: list[str]
    flagged_glacial: NDArray[np.bool_]
    vetted: dict[str, str]  # image id -> label from the assessment table
    vetted_lat: NDArray[np.float64]  # coordinates straight from the assessment table
    vetted_lon: NDArray[np.float64]
    vetted_label: NDArray[np.str_]

    def label_of(self, name: str) -> str:
        return self.vetted.get(name, "unvetted")

    def select(self, labels: set[str], min_percent: float = 0.0) -> NDArray[np.bool_]:
        """Mask of flagged images with one of ``labels`` and segmentation >= ``min_percent``."""
        lab = np.array([self.label_of(n) for n in self.flagged_name])
        return np.isin(lab, list(labels)) & (self.flagged_percent >= min_percent)


def _image_id(url_or_name: str) -> str:
    stem = Path(url_or_name).name
    return "_".join(stem.split("_")[:3])


def load_catalog(statevector: Path, assessment_csv: Path) -> DetectionCatalog:
    """Load ``output/statevector.json`` and the vetted assessment table."""
    with open(statevector) as fh:
        sv = json.load(fh)
    flagged = sv["data"]
    empty = sv["empty"]
    s_lat = np.array([v["lat"] for v in list(flagged.values()) + list(empty.values())], dtype=float)
    s_lon = np.array([v["lon"] for v in list(flagged.values()) + list(empty.values())], dtype=float)
    names = [_image_id(v.get("url", k)) for k, v in flagged.items()]
    everything = list(flagged.values()) + list(empty.values())
    s_glacial = np.array([is_glacial_host(v.get("title", "")) for v in everything], dtype=bool)
    f_glacial = np.array([is_glacial_host(v.get("title", "")) for v in flagged.values()], dtype=bool)
    vetted: dict[str, str] = {}
    v_lat: list[float] = []
    v_lon: list[float] = []
    v_lab: list[str] = []
    with open(assessment_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            label = classify_detection(row.get("comment") or "")
            vetted[_image_id(row["name"])] = label
            try:
                lat, lon = float(row["lat"]), float(row["lon"])
            except (TypeError, ValueError):
                continue  # a few rows have shifted columns
            v_lat.append(lat)
            v_lon.append(lon)
            v_lab.append(label)
    return DetectionCatalog(
        searched_lat=s_lat,
        searched_lon=s_lon,
        searched_glacial=s_glacial,
        flagged_lat=np.array([v["lat"] for v in flagged.values()], dtype=float),
        flagged_lon=np.array([v["lon"] for v in flagged.values()], dtype=float),
        flagged_percent=np.array([v.get("segmentation_percent", 0.0) for v in flagged.values()], dtype=float),
        flagged_name=names,
        flagged_glacial=f_glacial,
        vetted=vetted,
        vetted_lat=np.array(v_lat),
        vetted_lon=np.array(v_lon),
        vetted_label=np.array(v_lab),
    )


def latitude_band(lat: NDArray[np.float64], hemisphere: str, window: tuple[float, float] = (25.0, 60.0),
                  percentiles: tuple[float, float] = (5.0, 95.0)) -> tuple[float, float]:
    """Latitude band holding the central detections of one hemisphere, as (south edge, north edge).

    Detections are kept when their absolute latitude lies in ``window`` (mid-latitudes), and the
    band runs between the given percentiles of their latitudes.
    """
    if hemisphere not in ("north", "south"):
        raise ValueError("hemisphere must be 'north' or 'south'")
    lat = np.asarray(lat, dtype=float)
    sign = 1.0 if hemisphere == "north" else -1.0
    keep = lat[(sign * lat >= window[0]) & (sign * lat <= window[1])]
    if keep.size == 0:
        raise ValueError(f"no detections in the {hemisphere}ern window {window}")
    lo, hi = np.percentile(keep, percentiles)
    return float(lo), float(hi)


@dataclass(frozen=True)
class DetectionPoints:
    """Every detection that was not rejected, for maps and bands."""

    lat: NDArray[np.float64]
    lon: NDArray[np.float64]
    kind: NDArray[np.str_]  # 'confirmed' or 'candidate'
    strong: NDArray[np.bool_]  # confirmed, vetted 'maybe', or >= STRONG_SEGMENTATION_PERCENT segmented

    def count(self, kind: str, hemisphere: str) -> int:
        north = self.lat > 0 if hemisphere == "north" else self.lat < 0
        return int(((self.kind == kind) & north).sum())


def detection_points(cat: DetectionCatalog, strong_percent: float = STRONG_SEGMENTATION_PERCENT) -> DetectionPoints:
    """Confirmed detections (vetted table) and candidates: unvetted pipeline detections at any
    segmentation plus images vetted as 'maybe'. Rejected images are left out."""
    conf = cat.vetted_label == "confirmed"
    maybe = cat.vetted_label == "maybe"
    unvetted = cat.select({"unvetted"})
    lat = np.concatenate([cat.vetted_lat[conf], cat.flagged_lat[unvetted], cat.vetted_lat[maybe]])
    lon = np.concatenate([cat.vetted_lon[conf], cat.flagged_lon[unvetted], cat.vetted_lon[maybe]])
    n_conf, n_unv, n_maybe = int(conf.sum()), int(unvetted.sum()), int(maybe.sum())
    kind = np.array(["confirmed"] * n_conf + ["candidate"] * (n_unv + n_maybe))
    strong = np.concatenate([np.ones(n_conf, bool), cat.flagged_percent[unvetted] >= strong_percent,
                             np.ones(n_maybe, bool)])
    return DetectionPoints(lat=lat, lon=lon, kind=kind, strong=strong)


def detection_bands(points: DetectionPoints, window: tuple[float, float] = (25.0, 60.0),
                    percentiles: tuple[float, float] = (5.0, 95.0)) -> dict[str, tuple[float, float]]:
    """Brain terrain band per hemisphere from confirmed detections and strong candidates.

    Weak candidates (under STRONG_SEGMENTATION_PERCENT segmented) are mapped but left out of the
    band: in the vetted sample only 24-39% of them are real, against 78% of strong ones.
    """
    lat = points.lat[points.strong]
    return {h: latitude_band(lat, h, window, percentiles) for h in ("north", "south")}
