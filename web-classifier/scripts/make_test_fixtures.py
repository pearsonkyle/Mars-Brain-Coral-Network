"""Write the small JPEG 2000 files and reference outputs used by the vitest suite.

Run from the repo root: python web-classifier/scripts/make_test_fixtures.py
The reference .j2k files come from jp2_stream.py, so the tests check that the
TypeScript port writes byte-identical codestreams.
"""

from __future__ import annotations

import sys
from pathlib import Path

import glymur
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import jp2_stream as js

OUT = ROOT / "web-classifier" / "src" / "jp2" / "fixtures"

CASES = {
    "pcrl": {"prog": "PCRL", "numres": 6, "psizes": [(32, 32)], "cbsize": (16, 16)},
    "rpcl": {"prog": "RPCL", "numres": 6, "psizes": [(32, 32)], "cbsize": (16, 16)},
    "cprl": {"prog": "CPRL", "numres": 5, "psizes": [(32, 32)], "cbsize": (16, 16)},
    "lrcp_layers": {"prog": "LRCP", "numres": 5, "psizes": [(64, 64)], "cbsize": (16, 16), "cratios": (20, 5, 1)},
    "pcrl_offset_layers": {
        "prog": "PCRL",
        "numres": 5,
        "psizes": [(64, 64), (32, 32)],
        "cbsize": (16, 16),
        "cratios": (20, 5, 1),
        "grid_offset": (13, 7),
    },
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:300, 0:226]
    img = (400 + 300 * np.sin(x / 11.0) * np.cos(y / 9.0) + rng.normal(0, 40, x.shape)).clip(0, 1023)
    img = img.astype(np.uint16)
    for name, kwargs in CASES.items():
        src = OUT / f"{name}.jp2"
        glymur.Jp2k(str(src), data=img, plt=True, **kwargs)
        buf = src.read_bytes()
        layout = js.parse_header(buf)
        for reduce in (1, 2):
            stream = js.build_reduced_codestream(layout, reduce, lambda rs, b=buf: [b[s:e] for s, e in rs], max_gap=64)
            (OUT / f"{name}.r{reduce}.j2k").write_bytes(stream)
    print(f"wrote fixtures to {OUT}")


if __name__ == "__main__":
    main()
