"""Classifier masks for vetted images the search's output folder lacks, made with the kit's published model.

78 of the 287 vetted images have no mask in output/, so no spectral dataset could compare their flagged ground
with the rest. This runs example 05 (the published ONNX model on the image streamed at about 1 m a pixel) on each
and writes story/data/kit_masks/<image>.png (255 = flagged, 128 = image data, 0 = none). The search's own masks
came from its original pipeline, which this does not reproduce exactly: --check measures the agreement on images
that have both, into story/data/kit_masks/agreement.csv.

    python story/make_kit_masks.py --workers 3
    python story/make_kit_masks.py --check 12
"""

from __future__ import annotations

import argparse
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VETTED = ROOT / "story" / "data" / "vetted_sites_thermal_inertia.csv"
OUT = ROOT / "story" / "data" / "kit_masks"


def example() -> object:
    spec = importlib.util.spec_from_file_location("hirise_classify", ROOT / "python" / "examples" / "05_hirise_classify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def encode(mask: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """One 8-bit image for both: 255 flagged, 128 image data without a flag, 0 no image data."""
    return np.where(mask, 255, np.where(valid, 128, 0)).astype(np.uint8)


def agreement(new: np.ndarray, old: np.ndarray) -> dict[str, float]:
    """How two masks of one image compare: share of tiles that agree, and overlap over union of the flagged ones."""
    if new.shape != old.shape:
        raise ValueError(f"shapes differ: {new.shape} and {old.shape}")
    union = int((new | old).sum())
    return {"tiles": new.size, "new": int(new.sum()), "old": int(old.sum()), "agree": float((new == old).mean()),
            "iou": float((new & old).sum() / union) if union else 1.0}


def main() -> None:
    from PIL import Image

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=3, help="images at once (1 to 4)")
    ap.add_argument("--check", type=int, default=0, help="compare with this many of the search's own masks instead")
    a = ap.parse_args()
    if not 1 <= a.workers <= 4 or not 0 <= a.check <= 50:
        raise SystemExit("--workers must be 1 to 4 and --check 0 to 50")
    ex = example()
    t = pd.read_csv(VETTED)
    has = np.array([(ROOT / "output" / f"{n}_RED" / f"{n}_RED_classifier_mask.png").exists() for n in t["name"]])
    OUT.mkdir(parents=True, exist_ok=True)

    if a.check:
        names = t[has & (t["vetting"] == "yes")]["name"].sort_values().iloc[:: max(1, int(has.sum() // a.check))][: a.check]

        def one(obs: str) -> dict:
            mask = ex.classify(obs)[0]
            old = np.array(Image.open(ROOT / "output" / f"{obs}_RED" / f"{obs}_RED_classifier_mask.png")) > 0
            return {"name": obs, **agreement(mask, old)}

        with ThreadPoolExecutor(a.workers) as pool:
            rows = pd.DataFrame(list(pool.map(one, names)))
        rows.round(4).to_csv(OUT / "agreement.csv", index=False)
        print(rows.round(3).to_string(index=False))
        print(f"median agreement {rows['agree'].median():.3f}, overlap over union {rows['iou'].median():.2f}")
        return

    def make(obs: str) -> str:
        f = OUT / f"{obs}.png"
        if f.exists():
            return "kept"
        try:
            mask, valid, *_ = ex.classify(obs)
        except Exception as e:  # noqa: BLE001 - one image failing must not stop the others; it is reported
            return f"failed ({type(e).__name__}: {e})"[:120]
        Image.fromarray(encode(mask, valid), mode="L").save(f)
        return f"{int(mask.sum())} of {int(valid.sum())} tiles flagged"

    todo = list(t[~has]["name"])
    with ThreadPoolExecutor(a.workers) as pool:
        for obs, out in zip(todo, pool.map(make, todo), strict=True):
            print(f"{obs}: {out}", flush=True)


if __name__ == "__main__":
    main()
