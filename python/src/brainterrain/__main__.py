"""python -m brainterrain estimate [--maybe 0.5] [--unvetted tier|hemisphere|zero] [--bin 2.5] [--data DIR]"""

from __future__ import annotations

import argparse
import json

from brainterrain import __version__, data
from brainterrain.estimate import Options, estimate


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="brainterrain", description=__doc__)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser(
        "estimate", help="brain coral rate by latitude under your choices"
    )
    e.add_argument("--maybe", type=float, default=0.5, help="weight of a 'maybe' (0-1)")
    e.add_argument("--unvetted", choices=["tier", "hemisphere", "zero"], default="tier")
    e.add_argument(
        "--bin", type=float, default=2.5, help="latitude bin in degrees (0-10)"
    )
    e.add_argument(
        "--data",
        default=None,
        help="site/public/data folder (default: download from GitHub)",
    )
    a = ap.parse_args(argv)
    try:
        o = Options(maybe_weight=a.maybe, unvetted=a.unvetted, bin_deg=a.bin)
    except ValueError as err:
        ap.error(str(err))
    r = estimate(data.load_results(a.data), data.load_env(a.data), o)
    out = {
        "band_N": [round(v, 1) for v in r.band["N"]],
        "band_S": [round(v, 1) for v in r.band["S"]],
        "rate_30_50": {k: round(v, 4) for k, v in r.band_rate.items()},
        "precision": r.precision,
        "calibration": r.calibration,
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
