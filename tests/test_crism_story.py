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
    assert (use["dline"].abs() <= 15).all() and (use["dsample"].abs() <= 4).all()  # no far-off matches
    colour = yes[yes["band"] > 0]
    assert colour["median"].abs().max() < 0.01 and ((colour["lo"] <= 0) & (colour["hi"] >= 0)).all()


def test_overlay_writer_round_trips_values(tmp_path: Path) -> None:
    """The shared overlay writer: a value comes back from its byte to within half a step; NaN is 255."""
    import overlays
    from PIL import Image

    g = np.array([[0.1, 0.2, np.nan], [0.3, 0.4, 0.5]])
    idx = overlays.write(tmp_path, {"source": "test"}, {"X": "A value"}, {"ESP_000001_0001": {"grids": {"X": g}, "caption": "c"}})
    p = idx["params"]["X"]
    b = np.array(Image.open(tmp_path / idx["images"]["ESP_000001_0001"]["files"]["X"]))
    assert b[0, 2] == 255 and idx["sub"] == 1 and idx["images"]["ESP_000001_0001"]["shape"] == [2, 3]
    back = p["lo"] + b[1, 0] / 254 * (p["hi"] - p["lo"])
    assert back == pytest.approx(0.3, abs=(p["hi"] - p["lo"]) / 254)
    with pytest.raises(ValueError, match="no finite"):
        overlays.value_range([np.full((2, 2), np.nan)])


def test_survey_tables_show_no_water_excess_over_a_hundred_places() -> None:
    """CRISM multispectral survey: 100 confirmed places; no water, ice or clay band is stronger on brain coral."""
    t = pd.read_csv(ROOT / "story" / "data" / "crism" / "survey_inside_outside.csv")
    m = pd.read_csv(ROOT / "story" / "data" / "crism" / "survey_summary.csv").set_index(["factor", "vetting"])
    log = pd.read_csv(ROOT / "story" / "data" / "crism" / "survey_log.csv")
    assert len(log) == 287 and (log["outcome"] == "measured").sum() == t[t["registered"]]["name"].nunique() >= 170
    assert m.loc[("R770", "yes"), "places"] >= 100
    for band in ("BD1900R2", "BD1500_2", "BD3000", "BD1900_2"):
        r = m.loc[(band, "yes")]
        assert r["hi"] < 0.001 and abs(r["median_difference"]) < 0.0005, band  # under a tenth of a percent
        assert r["above_range"] <= 3, band
    # the survey lies about two pixels (330 m) from HiRISE, the size found for the targeted scenes
    one = t[t["registered"]].drop_duplicates("name")
    assert one["dsample"].median() == 2 and abs(one["dline"].median()) <= 1
    # where an image has both, the survey and the targeted scene agree on the brightness difference
    tt = pd.read_csv(mc.TABLE)
    both = t[t["registered"] & (t["factor"] == "R770")].merge(tt[tt["factor"] == "R770"], on="name", suffixes=("_s", "_t"))
    assert len(both) >= 10 and both["difference_s"].corr(both["difference_t"], method="spearman") > 0.7


def test_kit_mask_encoding_and_agreement() -> None:
    import make_kit_masks as km

    mask = np.array([[1, 0, 0], [0, 1, 0]], bool)
    valid = np.array([[1, 1, 0], [1, 1, 1]], bool)
    assert km.encode(mask, valid).tolist() == [[255, 128, 0], [128, 255, 128]]
    out = km.agreement(mask, np.array([[1, 1, 0], [0, 0, 0]], bool))
    assert out["agree"] == pytest.approx(4 / 6) and out["iou"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="shapes differ"):
        km.agreement(mask, mask[:1])


def test_cassis_tables_use_only_tested_placements_and_show_no_colour_difference() -> None:
    """story/make_cassis.py: what the site quotes, and that nothing is built on a placement that failed its test."""
    d = ROOT / "story" / "data" / "cassis"
    p, r, m = pd.read_csv(d / "placements.csv"), pd.read_csv(d / "sites.csv"), pd.read_csv(d / "summary.csv")
    used = p[p["placed"]]
    assert len(p) == 49 and p["name"].nunique() == 19 and len(used) >= 20
    alone = used[used["by"] == "alone"]
    assert (alone["r"] >= 0.2).all() and (alone["r"] - alone["r_rival"] >= 0.05 - 1e-4).all() and (alone["apart_km"] <= 0.15).all()
    assert (used[used["by"] == "pair"]["pair_r"] >= 0.8).all() and not used["at_edge"].any()
    # the two arrangements searched are unmirrored, and one observation never mixes them
    assert (used["line"] * used["sample"] == -1).all() and (used.groupby("uid")["line"].nunique() == 1).all()
    # every comparison comes from a placed image of that filter
    placed = set(zip(used["name"], used["uid"].astype(str), used["filter"], strict=True))
    for x in r[r["kind"] == "brightness"].itertuples():
        assert (x.name, str(x.uid), x.measure) in placed
    assert (r[["flagged", "others"]].min(axis=1) >= 30).all()
    colour = r[r["kind"] == "colour"]
    assert len(colour) >= 3 and not ((colour["z"] < colour["null_lo"]) | (colour["z"] > colour["null_hi"])).any()
    yes = m[(m["vetting"] == "yes") & (m["kind"] == "brightness")].iloc[0]
    assert yes["images"] >= 6 and yes["below_null"] == 0 and yes["above_null"] <= 2
    comp = json.loads((ROOT / "site" / "public" / "data" / "composition.json").read_text())["cassis"]
    assert comp["files_placed"] == len(used) and comp["by_vetting"]["yes"]["brightness"]["images"] == yes["images"]
    idx = json.loads((ROOT / "site" / "public" / "data" / "cassis" / "index.json").read_text())
    assert set(idx["images"]) == set(used["name"]) and "COLOUR" in idx["params"]


def test_spectral_difference_follows_neither_ice_nor_latitude() -> None:
    """story/make_spectral_trends.py: its correlation against scipy on planted data, and what the table says."""
    sys.path.insert(0, str(ROOT / "story"))
    import make_spectral_trends as tr

    x = np.arange(30.0)
    y = x**3
    y[4] = np.nan
    got = tr.trend(x, y)
    assert got["places"] == 29 and got["rho"] == pytest.approx(1.0) and got["p"] < 1e-10
    assert np.isnan(tr.trend(x[:5], x[:5])["rho"]) and np.isnan(tr.trend(x, np.ones(30))["rho"])
    t = pd.read_csv(ROOT / "story" / "data" / "crism" / "survey_trends.csv")
    assert len(t) == 36 and (t["places"] >= 80).all() and not t["passes_bonferroni"].any()
    ice = t[t["property"].isin(["abs_lat", "ci_0_1", "ci_1_5", "ci_5"])]
    assert (ice["rho"].abs() < 0.2).all() and (ice["p"] > 0.05).all()
    # a dust coat predicts brighter where colder at night: the sign is right, the trend is not significant
    cold = t[(t["factor"] == "R770") & (t["property"] == "themis_night_dt")].iloc[0]
    assert cold["rho"] < 0 and cold["p"] > 0.05


def test_brightness_of_flagged_ground_with_roughness_allowed_for() -> None:
    """story/make_spectral_trends.py: a planted share effect comes back when roughness also darkens the ground."""
    sys.path.insert(0, str(ROOT / "story"))
    import make_spectral_trends as tr

    rng = np.random.default_rng(2)
    share = (rng.random(4000) < 0.4).astype(float)
    rough = np.exp(rng.normal(0, 0.3, 4000) + 0.5 * share)  # flagged ground is rougher
    bright = 0.2 * (1 + 0.02 * share - 0.03 * (np.log(rough) - np.log(rough).mean()) / np.log(rough).std()) + rng.normal(0, 1e-4, 4000)
    got = tr.share_slopes(bright, share, rough)
    assert got["share_with_roughness"] == pytest.approx(0.02, abs=0.002) and got["per_sd_of_log_roughness"] == pytest.approx(-0.03, abs=0.002)
    assert got["share_alone"] < 0.005  # without roughness the shadows hide the brightening
    with pytest.raises(ValueError, match="too few"):
        tr.share_slopes(bright[:5], share[:5], rough[:5])
    t = pd.read_csv(ROOT / "story" / "data" / "crism" / "survey_roughness.csv")
    assert len(t) == 6 and (t["rough_ratio"] > 1.1).all()  # flagged ground is rougher at every scene
    signs = np.sign(t["share_with_roughness"])
    assert 0 < (signs > 0).sum() < len(t)  # and brighter at some, darker at others: no consistent brightening


def test_instruments_compared_image_by_image() -> None:
    """story/make_instrument_comparison.py: the table is the other tables side by side, and what the pairs say."""
    d = ROOT / "story" / "data"
    t, p = pd.read_csv(d / "compare" / "by_image.csv"), pd.read_csv(d / "compare" / "pairs.csv")
    assert t["name"].is_unique and len(p) == 22
    sv = pd.read_csv(d / "crism" / "survey_inside_outside.csv")
    one = sv[sv["registered"] & (sv["factor"] == "R770")].iloc[0]
    assert t.set_index("name").loc[one["name"], "crism_survey_bright"] == pytest.approx(one["difference"] / one["around"], abs=1e-5)
    cs = pd.read_csv(d / "cassis" / "sites.csv")
    assert t["cassis_bright"].notna().sum() == cs[cs["kind"] == "brightness"]["name"].nunique()
    c = p[p["images"] == "confirmed"].set_index(["a", "b"])
    # two spectrometers on the same ground rank the images alike
    assert c.loc[("crism_survey_bright", "mms_bright"), "rho"] > 0.8 and c.loc[("crism_survey_bright", "mms_bright"), "n"] >= 20
    # CRISM and CaSSIS share too few images for a verdict
    assert c.loc[("crism_survey_bright", "cassis_bright"), "n"] < 10 and c.loc[("crism_survey_bright", "cassis_bright"), "p"] > 0.05
    # brightness against the night temperature: the dust coat's sign, short of significance
    for b in ("mms_bright", "crism_survey_bright"):
        assert c.loc[("themis_night", b), "rho"] < 0 and c.loc[("themis_night", b), "p"] > 0.05
    comp = json.loads((ROOT / "site" / "public" / "data" / "composition.json").read_text())["compare"]
    assert len(comp["pairs"]["confirmed"]) == 11 and comp["images_measured"]["mms_bright"] == t["mms_bright"].notna().sum()
