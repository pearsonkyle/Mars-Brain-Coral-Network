"""The project's published tables, from a checkout or from GitHub.

``source`` is a folder holding ``results.json``, ``env.json`` and ``story.json`` (the site's
``site/public/data``), or None to download them from the repository at ``ref``. This is the only module
that touches the network.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

from brainterrain.rates import STATUS

REPO_RAW = "https://raw.githubusercontent.com/pearsonkyle/Mars-Brain-Coral-Network"
FILES = ("results.json", "env.json", "story.json")


def _read(name: str, source: str | Path | None, ref: str) -> Any:
    if name not in FILES:
        raise ValueError(f"unknown file {name!r}; one of {', '.join(FILES)}")
    if source is not None:
        path = Path(source) / name
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found: pass the site's public/data folder, or source=None to download"
            )
        with path.open() as f:
            return json.load(f)
    if not ref.replace("-", "").replace("_", "").replace("/", "").isalnum():
        raise ValueError(f"ref {ref!r} is not a branch, tag or commit")
    url = f"{REPO_RAW}/{ref}/site/public/data/{name}"
    with urllib.request.urlopen(url, timeout=60) as resp:
        return json.load(resp)


def load_results(source: str | Path | None = None, ref: str = "main") -> pd.DataFrame:
    """Every searched HiRISE image: id, lat, lon, status (searched ... vetted_yes), segmented share (%), scale."""
    raw = _read("results.json", source, ref)
    c = raw["columns"]
    df = pd.DataFrame(
        {k: c[k] for k in ("id", "lat", "lon", "status", "coverage", "scale")}
    )
    df["status"] = [
        raw["statuses"][s] if isinstance(s, int) else s for s in df["status"]
    ]
    bad = set(df["status"]) - set(STATUS)
    if bad:
        raise ValueError(f"unexpected status values {sorted(bad)}")
    return df


def load_env(source: str | Path | None = None, ref: str = "main") -> pd.DataFrame:
    """SWIM ice consistency (0-1, 1-5, >5 m), MOLA elevation and 2 km slope at each image centre, same order."""
    raw = _read("env.json", source, ref)
    return pd.DataFrame(raw["columns"])


def load_story(source: str | Path | None = None, ref: str = "main") -> dict[str, Any]:
    """Every number the Story page shows, as story/make_story.py wrote it."""
    return _read("story.json", source, ref)
