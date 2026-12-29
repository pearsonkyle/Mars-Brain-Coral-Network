"""Detection rate by latitude under your own choices: the Python twin of the site's "Your own estimate".

The defaults reproduce story.json; the site's port (site/src/estimate/rates.ts) is tested against the same numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from brainterrain.rates import half_max_band, rate_by, tier_of

Unvetted = Literal["tier", "hemisphere", "zero"]
LAT_EDGE = 60.0
BAND = (30.0, 50.0)


@dataclass(frozen=True)
class Options:
    """Choices behind the latitude profile. Ranges are checked in ``__post_init__``."""

    maybe_weight: float = 0.5
    unvetted: Unvetted = "tier"
    bin_deg: float = 2.5
    ci15_min: float | None = None
    slope_max: float | None = None
    elev_min: float | None = None
    elev_max: float | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.maybe_weight <= 1:
            raise ValueError("maybe_weight must be from 0 to 1")
        if not 0 < self.bin_deg <= 10:
            raise ValueError("bin_deg must be over 0 and at most 10 degrees")
        if self.unvetted not in ("tier", "hemisphere", "zero"):
            raise ValueError("unvetted must be 'tier', 'hemisphere' or 'zero'")
        if self.ci15_min is not None and not -1 <= self.ci15_min <= 1:
            raise ValueError("ci15_min must be from -1 to 1")
        if self.slope_max is not None and not 0 <= self.slope_max <= 90:
            raise ValueError("slope_max must be from 0 to 90 degrees")


@dataclass
class Estimate:
    rows: list[dict[str, float]]
    band: dict[str, tuple[float, float]]
    band_rate: dict[str, float]
    precision: dict[str, dict[str, float]]
    calibration: dict[str, float | None]
    kept: int
    weights: np.ndarray = field(repr=False)


def _vetted_weight(status: str, maybe: float) -> float:
    return {"vetted_yes": 1.0, "vetted_maybe": maybe, "vetted_no": 0.0}[status]


def estimate(
    images: pd.DataFrame, env: pd.DataFrame, o: Options | None = None
) -> Estimate:
    """Share of images with brain coral per latitude bin, the half-maximum bands and the 30-50 deg rates."""
    o = o or Options()
    if len(env) != len(images):
        raise ValueError(f"env has {len(env)} rows, images {len(images)}")
    status = images["status"].to_numpy()
    lat = images["lat"].to_numpy(dtype=float)
    tiers = np.array([tier_of(float(c)) for c in images["coverage"]])
    vetted = np.isin(status, ["vetted_yes", "vetted_maybe", "vetted_no"])
    vw = np.array(
        [
            _vetted_weight(s, o.maybe_weight) if v else 0.0
            for s, v in zip(status, vetted, strict=True)
        ]
    )
    prec: dict[str, dict[str, float]] = {}
    for t in ("strong", "moderate", "weak"):
        m = vetted & (tiers == t)
        prec[t] = {
            "n": int(m.sum()),
            "precision": float(vw[m].mean()) if m.any() else 0.0,
        }
    tier_w = np.array([prec[t]["precision"] if t in prec else 0.0 for t in tiers])
    cal: dict[str, float | None] = {}
    for h, side in (("N", lat > 0), ("S", lat < 0)):
        m = vetted & (tiers != "none") & side
        pred = tier_w[m].sum()
        cal[h] = float(vw[m].sum() / pred) if pred > 0 else None
    elev = env["elev_m"].to_numpy(dtype=float)
    keep = np.ones(len(images), bool)
    if any(v is not None for v in (o.ci15_min, o.slope_max, o.elev_min, o.elev_max)):
        keep &= ~np.isnan(elev)
        if o.ci15_min is not None:
            keep &= env["ci_1_5"].fillna(-1).to_numpy(dtype=float) >= o.ci15_min
        if o.slope_max is not None:
            keep &= (
                env["slope_deg_2km"].fillna(np.inf).to_numpy(dtype=float) <= o.slope_max
            )
        if o.elev_min is not None:
            keep &= elev >= o.elev_min
        if o.elev_max is not None:
            keep &= elev <= o.elev_max
    w = np.where(vetted, vw, 0.0)
    if o.unvetted != "zero":
        scale = np.ones(len(images))
        if o.unvetted == "hemisphere":
            scale = np.where(lat > 0, cal["N"] or 1.0, cal["S"] or 1.0)
        w = np.where(vetted, vw, np.minimum(1.0, tier_w * scale))
    x = np.where(keep, lat, np.nan)
    edges = [round(e, 3) for e in np.arange(-LAT_EDGE, LAT_EDGE + 1e-9, o.bin_deg)]
    rows = rate_by(x, w, edges)
    centres = np.array([(r["lo"] + r["hi"]) / 2 for r in rows])
    rate = np.array([r["rate"] for r in rows])
    n_ = centres > 0
    s_ = centres < 0
    bn = half_max_band(centres[n_], rate[n_])
    bs = half_max_band(-centres[s_][::-1], rate[s_][::-1])
    in_band = (
        keep & ~np.isnan(elev) & (np.abs(lat) >= BAND[0]) & (np.abs(lat) < BAND[1])
    )
    band_rate = {
        h: float(w[in_band & side].mean())
        for h, side in (("N", lat > 0), ("S", lat < 0))
    }
    return Estimate(
        rows, {"N": bn, "S": (-bs[1], -bs[0])}, band_rate, prec, cal, int(keep.sum()), w
    )
