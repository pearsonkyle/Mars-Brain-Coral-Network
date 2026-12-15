"""Export the classifier search results for the GitHub Pages map.

Reads ``output/statevector.json`` (every HiRISE image the pipeline searched),
``Brain Coral Assessment - Revised_Table.csv`` (images people vetted) and the
classifier masks in ``output/<image>/``, and writes:

- ``site/public/data/results.json``: one compact, column-oriented table
- ``site/public/data/masks/<ID>.png``: classifier masks (one pixel per 128 m tile)

Run from the repo root: ``python site/scripts/export_results.py``
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

# status codes in results.json, most interesting last so they draw on top
SEARCHED, FLAGGED, VETTED_NO, VETTED_MAYBE, VETTED_YES = range(5)
STATUS_NAMES = ["searched", "flagged", "vetted_no", "vetted_maybe", "vetted_yes"]


def observation_id(name: str) -> str:
    """'ESP_011282_1975_RED' -> 'ESP_011282_1975'."""
    return "_".join(name.split("_")[:3])


def vetting_status(comment: str) -> int:
    """Map a free-text reviewer comment to a status code."""
    text = comment.strip().lower()
    if text.startswith(("yes", "partially")):
        return VETTED_YES
    if text.startswith("maybe"):
        return VETTED_MAYBE
    if text.startswith(("no", "mostly no", "(no")):
        return VETTED_NO
    return VETTED_MAYBE


def east_lon(lon: float) -> float:
    """Longitude in [-180, 180)."""
    return ((lon + 180.0) % 360.0) - 180.0


def load_vetting(path: Path) -> dict[str, dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {
        observation_id(r["name"]): {
            "comment": r["comment"].strip(),
            "commenter": r["commenter"].strip(),
            "status": vetting_status(r["comment"]),
        }
        for r in rows
        if r.get("name")
    }


def build_table(statevector: dict[str, Any], vetting: dict[str, dict[str, Any]], masks: set[str]) -> dict[str, Any]:
    """Column-oriented table, sorted so higher status codes come last."""
    rows = []
    for group, flagged in (("empty", False), ("data", True)):
        for name, d in statevector[group].items():
            oid = observation_id(name)
            status = FLAGGED if flagged else SEARCHED
            vet = vetting.get(oid)
            if vet:
                status = vet["status"]
            rows.append(
                {
                    "id": oid,
                    "lat": round(float(d["lat"]), 3),
                    "lon": round(east_lon(float(d["lon"])), 3),
                    "status": status,
                    "scale": d.get("scale"),
                    "tiles": int(d.get("mask_sum", 0)),
                    "coverage": round(float(d.get("segmentation_percent", 0) or 0), 2),  # already a percentage
                    "date": (d.get("acq_date") or "")[:10],
                    "title": (d.get("title") or "").strip(),
                    "mask": int(oid in masks),
                    "comment": vet["comment"] if vet else "",
                }
            )
    rows.sort(key=lambda r: (r["status"], r["id"]))
    columns = ["id", "lat", "lon", "status", "scale", "tiles", "coverage", "date", "title", "mask", "comment"]
    return {
        "statuses": STATUS_NAMES,
        "count": len(rows),
        "columns": {c: [r[c] for r in rows] for c in columns},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-dir", default=str(ROOT / "output"))
    parser.add_argument("--vetting", default=str(ROOT / "Brain Coral Assessment - Revised_Table.csv"))
    parser.add_argument("--dest", default=str(ROOT / "site" / "public" / "data"))
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    dest = Path(args.dest)
    mask_dir = dest / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    masks: set[str] = set()
    for png in sorted(out_dir.glob("*/*_classifier_mask.png")):
        oid = observation_id(png.parent.name)
        shutil.copyfile(png, mask_dir / f"{oid}.png")
        masks.add(oid)

    with (out_dir / "statevector.json").open() as f:
        statevector = json.load(f)
    table = build_table(statevector, load_vetting(Path(args.vetting)), masks)
    with (dest / "results.json").open("w") as f:
        json.dump(table, f, separators=(",", ":"))
    counts = {name: table["columns"]["status"].count(i) for i, name in enumerate(STATUS_NAMES)}
    print(f"{table['count']} images, {len(masks)} masks, {counts}")


if __name__ == "__main__":
    main()
