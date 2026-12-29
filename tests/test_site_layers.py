"""The map's per-tile night layers (story/make_site_layers.py) against the thermal survey's own numbers.

Two independent pipelines: the survey (Mars-Liquid-Water-Climatology themis_seasons.py, per THEMIS image)
and the layer (per tile, averaged over up to six night images). Brain coral minus the rest of the image must agree.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SITES = ROOT / "site" / "public" / "data" / "sites"
PIL = pytest.importorskip("PIL.Image")


def _grid(layer: dict, shape: list[int], dtype: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(layer["data"]), dtype).reshape(shape)


def test_night_layer_agrees_with_the_thermal_survey() -> None:
    th = pd.read_csv(ROOT / "story" / "data" / "thermal_by_site.csv").query(
        "factor == 'themis_night_dt'"
    )
    survey, layer = [], []
    for _, r in th.iterrows():
        f = SITES / f"{r['name']}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        night = d["layers"].get("themis_night")
        if not night:
            continue
        t = _grid(night, d["grid"], "i1").astype(float)
        t[t == night["missing"]] = np.nan
        t *= night["scale"]
        valid = _grid(d["layers"]["valid"], d["grid"], "u1") > 0
        with PIL.open(
            ROOT / "site" / "public" / "data" / "masks" / f"{r['name']}.png"
        ) as im:
            mask = np.asarray(im) > 127
        ok = valid & np.isfinite(t)
        if (ok & mask).sum() < 3 or (ok & ~mask).sum() < 3:
            continue
        survey.append(r.inside - r.around)
        layer.append(np.nanmean(t[ok & mask]) - np.nanmean(t[ok & ~mask]))
    if len(survey) < 50:
        pytest.skip("site layers not built (python story/make_site_layers.py themis)")
    s, m = np.array(survey), np.array(layer)
    assert np.corrcoef(s, m)[0, 1] > 0.95
    assert abs(np.median(s) - np.median(m)) < 0.1
    assert (np.sign(s) == np.sign(m)).mean() > 0.9
