"""story/make_crism.py: the tables behind the CRISM figures and overlays (no network)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "story"))
sys.path.insert(0, str(ROOT / "python" / "src"))

import make_crism as mc
from brainterrain import crism


def _row(name: str, lat: float, product: str, diff: float, vetting: str = "yes") -> dict:
    return {"name": name, "lat": lat, "lon": 26.3, "vetting": vetting, "product": product, "ls": 71.0,
            "factor": "BD1900R2", "inside": diff, "around": 0.0, "random": 0.0, "random_lo": -0.001,
            "random_hi": 0.001, "difference": diff}


def test_repeat_images_of_one_place_count_once() -> None:
    t = pd.DataFrame([_row("A", 35.47, "frt1", 0.002), _row("B", 35.49, "frt1", 0.004), _row("C", 38.4, "hrl2", -0.002),
                      _row("D", 35.48, "frt1", 0.0, "no")])
    pl = mc.places(t)
    assert len(pl) == 3
    ab = pl[pl["name"] == "A + B"].iloc[0]
    assert ab["difference"] == pytest.approx(0.003)
    s = mc.summary_table(pl).set_index("vetting")
    assert s.loc["yes", "places"] == 2 and s.loc["yes", "above_range"] == 1 and s.loc["yes", "below_range"] == 1
    assert s.loc["no", "above_range"] == 0


def test_overlay_range_covers_the_bulk_and_is_round() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(0.004, 0.002, 5000)
    lo, hi = mc.overlay_range([a, np.array([np.nan, 50.0])])
    assert lo <= np.percentile(a, 1) and hi >= np.percentile(a, 99) and hi < 0.02
    assert lo == pytest.approx(round(lo, 4))
    with pytest.raises(ValueError):
        mc.overlay_range([np.array([np.nan])])


def test_coverage_is_validated(tmp_path: Path) -> None:
    head = "image_id,lat,lon,vetting,product,ls,incidence,share_of_hirise,label_url\n"
    f = tmp_path / "c.csv"
    f.write_text(head + "ESP_016782_2205,95,1,yes,p,1,1,0.5,https://pds-geosciences.wustl.edu/x.xml\n")
    with pytest.raises(SystemExit, match="latitude"):
        mc.read_coverage(f)
    f.write_text(head + "ESP_016782_2205,40,1,yes,p,1,1,0.5,https://example.com/x.xml\n")
    with pytest.raises(SystemExit, match="label_url"):
        mc.read_coverage(f)
    cov = mc.read_coverage(mc.COVERAGE)
    assert mc.best_products(cov)["image_id"].is_unique


def test_published_overlays_decode_to_their_statistics() -> None:
    """The site's files: every overlay exists with the indexed shape, 4 x the mask's, and its values are in range."""
    from PIL import Image

    index = json.loads((mc.SITE / "index.json").read_text())
    assert index["sub"] == mc.SUB and set(index["params"]) == set(mc.OVERLAYS)
    assert len(index["images"]) >= 15
    for obs, im in index["images"].items():
        mask = np.array(Image.open(ROOT / "site" / "public" / "data" / "masks" / f"{obs}.png"))
        assert im["shape"] == [mask.shape[0] * mc.SUB, mask.shape[1] * mc.SUB], obs
        for p, name in im["files"].items():
            b = np.array(Image.open(mc.SITE / name))
            assert b.shape == tuple(im["shape"]) and b.dtype == np.uint8
            assert (b != 255).mean() > 0.05, (obs, p)
        # the overlay's median over brain coral cells is near the table's tile median (different averaging)
        r = index["params"]["R770"]
        v = crism.from_bytes(np.array(Image.open(mc.SITE / im["files"]["R770"])), r["lo"], r["hi"])
        brain = np.kron(mask > 0, np.ones((mc.SUB, mc.SUB), bool))
        med = np.nanmedian(v[brain])
        assert med == pytest.approx(im["stats"]["R770"]["inside"], abs=0.02), obs


def test_published_table_matches_the_archive_and_shows_no_difference() -> None:
    """Our 1930 nm band depth equals the archive's BD1900_2 on every scene; confirmed places show no water excess."""
    t = pd.read_csv(mc.TABLE)
    assert t["archive_check"].max() < 2e-5
    assert {"RBR", "BD530_2", "ISLOPE1", "BD1930_if", "BD1900_2_if"} <= set(t["factor"])
    pl = mc.places(t)
    yes = pl[(pl["vetting"] == "yes") & (pl["factor"] == "BD1900R2")]
    assert len(yes) == 9 and abs(yes["difference"].median()) < 0.001
    assert not ((yes["inside"] > yes["random_hi"]).any())


def test_site_composition_file_is_the_tables() -> None:
    """The file the site's assistant reads is rebuilt from the committed tables and equals what is published."""
    import make_composition as comp

    built = json.loads(json.dumps(comp.build()))
    published = json.loads(comp.OUT.read_text())
    assert built == published
    assert len(built["crism"]["images"]) == 18
    assert built["crism"]["archive_check_max"] < 2e-5


def test_mms_tables_show_no_colour_difference_over_the_confirmed_images() -> None:
    """Tianwen-1 MMS: interpreted images are registered and off the strip's edge; the median colour is flat."""
    s = pd.read_csv(ROOT / "story" / "data" / "mms" / "sites.csv")
    b = pd.read_csv(ROOT / "story" / "data" / "mms" / "bands.csv")
    m = pd.read_csv(ROOT / "story" / "data" / "mms" / "summary.csv")
    assert (b.groupby(["name", "orbit"])["band"].count() == 23).all()
    use = s[s["interpreted"]]
    assert use["registered"].all() and not use["at_edge"].any() and (use["pixels"] >= 60).all()
    assert (s["work_modes"] == "0x36").all()
    pair = s.set_index(["name", "orbit"])["interpreted"]
    assert pair["ESP_040351_2210", 1073] and not pair["ESP_046180_2225", 5210]  # well inside a strip; at an edge
    yes = m[m["vetting"] == "yes"]
    assert yes["images"].iloc[0] == use[use["vetting"] == "yes"]["name"].nunique() >= 30
    colour = yes[yes["band"] > 0]
    assert colour["median"].abs().max() < 0.01 and ((colour["lo"] <= 0) & (colour["hi"] >= 0)).all()
