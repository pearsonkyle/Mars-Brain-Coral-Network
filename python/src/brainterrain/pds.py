"""PDS3 labels and map geometry for HiRISE RDRs (equirectangular) and THEMIS projected products (sinusoidal).

Pixel coordinates count from the top-left corner of the image (0 at the edge, so pixel centres are at 0.5).
The formulas follow the HiRISE DSMAP.CAT description and match the thermal thread's implementation in
Mars-Liquid-Water-Climatology (scripts/terrain_thermal.py, scripts/themis_seasons.py).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

_LINE = re.compile(r"^\s*([A-Z0-9_^:]+)\s*=\s*(.*?)\s*$")


def _value(raw: str) -> Any:
    v = re.sub(r"\s*<[^>]*>\s*$", "", raw).strip()  # drop units
    if v.startswith('"'):
        return v.strip('"')
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def parse_label(text: str) -> dict[str, Any]:
    """Every ``KEY = value`` of a PDS3 label, flattened (the first of repeated keys wins), units dropped.

    Multi-line quoted values keep their first line; comments are skipped.
    """
    out: dict[str, Any] = {}
    for line in text.splitlines():
        if line.lstrip().startswith("/*"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        key, raw = m.groups()
        if key in ("OBJECT", "END_OBJECT", "GROUP", "END_GROUP"):
            continue
        out.setdefault(key, _value(raw))
    return out


def sun_azimuth(label: str | dict[str, Any]) -> float:
    """Direction toward the sun, clockwise from north, in degrees: (SUB_SOLAR_AZIMUTH - NORTH_AZIMUTH) mod 360."""
    lab = parse_label(label) if isinstance(label, str) else label
    return float((lab["SUB_SOLAR_AZIMUTH"] - lab["NORTH_AZIMUTH"]) % 360.0)


def dn_to_if(dn: ArrayLike, label: str | dict[str, Any]) -> np.ndarray:
    """HiRISE RDR DN to I/F: DN * SCALING_FACTOR + OFFSET (the label's own numbers)."""
    lab = parse_label(label) if isinstance(label, str) else label
    return np.asarray(dn, dtype=float) * lab["SCALING_FACTOR"] + lab["OFFSET"]


@dataclass(frozen=True)
class HiriseGeometry:
    """Equirectangular HiRISE RDR: pixel (line, sample) to planetocentric latitude and east longitude."""

    label: dict[str, Any] = field(repr=False)

    @classmethod
    def from_label(cls, text: str) -> HiriseGeometry:
        lab = parse_label(text)
        if lab.get("MAP_PROJECTION_TYPE") != "EQUIRECTANGULAR":
            raise ValueError("only equirectangular RDRs (|lat| < 65) are read")
        return cls(lab)

    @property
    def lines(self) -> int:
        return int(self.label["LINES"])

    @property
    def samples(self) -> int:
        return int(self.label["LINE_SAMPLES"])

    def pixel_to_latlon(
        self, line: ArrayLike, sample: ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        lab, res = self.label, self.label["MAP_RESOLUTION"]
        lat = (lab["LINE_PROJECTION_OFFSET"] - np.asarray(line, float)) / res
        lon = lab["CENTER_LONGITUDE"] + (
            np.asarray(sample, float) - lab["SAMPLE_PROJECTION_OFFSET"]
        ) / (res * np.cos(np.radians(lab["CENTER_LATITUDE"])))
        return lat, lon % 360.0

    def latlon_to_pixel(
        self, lat: ArrayLike, lon: ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        lab, res = self.label, self.label["MAP_RESOLUTION"]
        dlon = (
            np.asarray(lon, float) - lab["CENTER_LONGITUDE"] + 180.0
        ) % 360.0 - 180.0
        line = lab["LINE_PROJECTION_OFFSET"] - np.asarray(lat, float) * res
        sample = lab["SAMPLE_PROJECTION_OFFSET"] + dlon * res * np.cos(
            np.radians(lab["CENTER_LATITUDE"])
        )
        return line, sample


@dataclass(frozen=True)
class SinusoidalGeometry:
    """THEMIS projected products (IRPBT, sinusoidal): pixel to latitude and east longitude."""

    label: dict[str, Any] = field(repr=False)

    def pixel_to_latlon(
        self, line: ArrayLike, sample: ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        lab, res = self.label, self.label["MAP_RESOLUTION"]
        lat = (lab["LINE_PROJECTION_OFFSET"] - np.asarray(line, float)) / res
        lon = lab["CENTER_LONGITUDE"] + (
            np.asarray(sample, float) - lab["SAMPLE_PROJECTION_OFFSET"]
        ) / (res * np.cos(np.radians(lat)))
        return lat, lon % 360.0

    def latlon_to_pixel(
        self, lat: ArrayLike, lon: ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        lab, res = self.label, self.label["MAP_RESOLUTION"]
        la = np.asarray(lat, float)
        dlon = (
            np.asarray(lon, float) - lab["CENTER_LONGITUDE"] + 180.0
        ) % 360.0 - 180.0
        return lab["LINE_PROJECTION_OFFSET"] - la * res, lab[
            "SAMPLE_PROJECTION_OFFSET"
        ] + dlon * res * np.cos(np.radians(la))
