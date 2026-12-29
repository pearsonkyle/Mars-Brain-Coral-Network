"""A labelling set of southern brain coral candidates for the thermal tests (site/public/data/label_sets/).

The south's thermal results rest on the classifier's candidates alone (no southern site has been vetted by a
person). This picks about 30 of the southern candidates that have a THEMIS inertia measurement, one image per
place, balanced over latitude bands and candidate strength, for a person to label blind on the site's Label
page (``#/analyze/label?set=south-thermal``). The place imaged most often (a monitored slope that once
dominated the southern contrast) is always in. Nothing here is labelled by the script.

    python story/make_label_set.py   # after story/make_thermal_checks.py
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LOCATION_DEG = (
    0.1  # as story/make_thermal_checks.py: repeat images of one place share a cell
)
BANDS = ((25.0, 35.0), (35.0, 40.0), (40.0, 45.0), (45.0, 60.0))
NAME = "south-thermal"


def south_thermal_set(
    points: dict[str, list[Any]], known: set[str], n_per: int = 4, seed: int = 1
) -> dict[str, Any]:
    """Pick ``n_per`` places per latitude band x strength (strong; weak or faint) among southern candidates
    in ``points`` (``contrast`` of thermal_checks.json) whose image id is in ``known`` (the site's results),
    one image per place, strata taking turns in the list. The most imaged place (3 or more images) leads."""
    if not (isinstance(n_per, int) and 1 <= n_per <= 50):
        raise ValueError("n_per must be an integer from 1 to 50")
    places: dict[tuple[int, int], list[tuple[str, float, str]]] = {}
    for i, lat, lon, g in zip(
        points["id"], points["lat"], points["lon"], points["group"], strict=True
    ):
        if lat >= 0 or not g.startswith("candidate") or i not in known:
            continue
        key = (round(lat / LOCATION_DEG), round(lon / LOCATION_DEG))
        places.setdefault(key, []).append((i, lat, g.removeprefix("candidate ")))
    rand = random.Random(seed)
    items: list[dict[str, str]] = []
    keys = sorted(places)
    most = max(keys, key=lambda k: (len(places[k]), k), default=None)
    if most is not None and len(places[most]) >= 3:
        items.append(
            {
                "id": min(x[0] for x in places[most]),
                "stratum": "most imaged place",
            }
        )
        keys.remove(most)
    strata: dict[str, list[tuple[int, int]]] = {}
    for lo, hi in BANDS:
        for s in ("strong", "weak"):
            strata[f"{lo:.0f}–{hi:.0f}°S {s}"] = []
    for k in keys:
        lat = abs(sum(x[1] for x in places[k]) / len(places[k]))
        strong = any(x[2] == "strong" for x in places[k])
        band = next(((lo, hi) for lo, hi in BANDS if lo <= lat < hi), None)
        if band is not None:
            strata[
                f"{band[0]:.0f}–{band[1]:.0f}°S {'strong' if strong else 'weak'}"
            ].append(k)
    picks = {s: rand.sample(v, min(n_per, len(v))) for s, v in strata.items()}
    for j in range(n_per):
        for s, v in picks.items():
            if j < len(v):
                items.append(
                    {
                        "id": rand.choice(sorted(x[0] for x in places[v[j]])),
                        "stratum": s,
                    }
                )
    return {
        "name": NAME,
        "title": "Southern candidates for the thermal tests",
        "description": (
            "Classifier candidates south of 25°S with a THEMIS inertia measurement, one image per place, "
            "balanced over latitude and candidate strength. Label each as you would any image; the answers "
            "say which southern places the thermal results can rest on."
        ),
        "seed": seed,
        "items": items,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--checks",
        type=Path,
        default=ROOT / "site" / "public" / "data" / "thermal_checks.json",
    )
    ap.add_argument(
        "--results",
        type=Path,
        default=ROOT / "site" / "public" / "data" / "results.json",
    )
    ap.add_argument(
        "--per",
        type=int,
        default=4,
        help="places per latitude band and strength (1-50)",
    )
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "site" / "public" / "data" / "label_sets" / f"{NAME}.json",
    )
    args = ap.parse_args()
    for p in (args.checks, args.results):
        if not p.exists():
            raise SystemExit(
                f"{p} not found (run story/make_thermal_checks.py and the site's data build first)"
            )
    points = json.loads(args.checks.read_text())["contrast"]
    known = set(json.loads(args.results.read_text())["columns"]["id"])
    try:
        out = south_thermal_set(points, known, args.per, args.seed)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    counts: dict[str, int] = {}
    for x in out["items"]:
        counts[x["stratum"]] = counts.get(x["stratum"], 0) + 1
    print(
        f"wrote {args.out}: {len(out['items'])} images; "
        + ", ".join(f"{k} {v}" for k, v in counts.items())
    )


if __name__ == "__main__":
    main()
