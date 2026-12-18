"""Do two instruments agree, image by image? Run it on this study's table, or against your own measurement.

story/data/compare/by_image.csv has one row per HiRISE image and one column per instrument: how the ground the
classifier flags differs from the rest of that image (CRISM brightness and 1.9 µm band, CaSSIS and Tianwen-1
brightness, OMEGA albedo, THEMIS night temperature and thermal inertia). This prints, for a pair of columns, how
many images both measured, the rank correlation with its p value (by shuffling) and how often the signs agree.

    python 12_compare_instruments.py                                   # every pair the study reports
    python 12_compare_instruments.py --a crism_survey_bright --b mms_bright
    python 12_compare_instruments.py --mine my_values.csv              # your column against every instrument

``--mine`` takes a CSV with the columns ``name`` (a HiRISE id such as ESP_016782_2205) and ``value`` (your number
for that image: brain coral minus the rest, in any unit). Ranks are compared, so units do not matter.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np
from brainterrain import agree

TABLE = Path(__file__).resolve().parents[2] / "story" / "data" / "compare" / "by_image.csv"
PAIRS = [("crism_survey_bright", "crism_targeted_bright"), ("crism_survey_bright", "cassis_bright"),
         ("crism_survey_bright", "mms_bright"), ("themis_night", "mms_bright"), ("themis_night", "crism_survey_bright"),
         ("themis_inertia", "crism_survey_bright"), ("themis_night", "themis_inertia")]
META = {"name", "lat", "lon", "vetting"}


def read_table(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    if not path.is_file():
        raise SystemExit(f"{path}: no such file")
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "name" not in rows[0]:
        raise SystemExit(f"{path}: needs a header with a 'name' column")
    return rows, [c for c in rows[0] if c not in META]


def column(rows: list[dict[str, str]], name: str) -> np.ndarray:
    def number(v: str | None) -> float:
        try:
            return float(v) if v not in (None, "") else np.nan
        except ValueError:
            raise SystemExit(f"column {name}: '{v}' is not a number") from None

    return np.array([number(r.get(name)) for r in rows])


def read_mine(path: Path) -> dict[str, float]:
    rows, _ = read_table(path)
    if "value" not in rows[0]:
        raise SystemExit(f"{path}: needs the columns name and value")
    bad = [r["name"] for r in rows if not re.fullmatch(r"(ESP|PSP)_\d{6}_\d{4}", r["name"])]
    if bad:
        raise SystemExit(f"{path}: not a HiRISE id: {bad[0]}")
    return dict(zip([r["name"] for r in rows], column(rows, "value"), strict=True))


def report(a: str, b: str, x: np.ndarray, y: np.ndarray) -> None:
    got = agree.agreement(x, y)
    if np.isnan(got.rho):
        print(f"{a} against {b}: {got.n} images in common, too few to rank (signs agree in {got.same_sign})")
    else:
        print(f"{a} against {b}: {got.n} images, rank correlation {got.rho:+.2f} (p {got.p:.3g}), "
              f"same sign in {got.same_sign} of {got.n}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", type=Path, default=TABLE, help="the per-image table (default: this study's)")
    ap.add_argument("--a", help="first column")
    ap.add_argument("--b", help="second column")
    ap.add_argument("--mine", type=Path, help="CSV with name,value: your measurement per image")
    ap.add_argument("--vetting", choices=["yes", "maybe", "no", "all"], default="yes",
                    help="which images: confirmed brain coral (default), maybe, rejected, or all")
    a = ap.parse_args()
    rows, cols = read_table(a.table)
    if a.vetting != "all":
        rows = [r for r in rows if r.get("vetting") == a.vetting]
    if not rows:
        raise SystemExit("no images of that vetting in the table")
    print(f"{len(rows)} images ({'all vetted' if a.vetting == 'all' else 'vetting ' + a.vetting}); columns: {', '.join(cols)}")
    if a.mine:
        mine = read_mine(a.mine)
        y = np.array([mine.get(r["name"], np.nan) for r in rows])
        for c in cols:
            report("yours", c, y, column(rows, c))
        return
    if bool(a.a) != bool(a.b):
        raise SystemExit("give both --a and --b, or neither")
    for x, y in ([(a.a, a.b)] if a.a else PAIRS):
        for c in (x, y):
            if c not in cols:
                raise SystemExit(f"no column {c}; there are: {', '.join(cols)}")
        report(x, y, column(rows, x), column(rows, y))
    print("Ranks are compared because units, pixel sizes and seasons differ. Several pairs are tested: a single p "
          "near 0.05 is expected by chance.")


if __name__ == "__main__":
    main()
