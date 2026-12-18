"""CaSSIS stitched strips: label, placement on the ground, masked registration, stretch-free comparisons."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from brainterrain import cassis

LABEL = (Path(__file__).parent / "fixtures" / "cas_cal_sc_20221018T025745-PAN-850086452-sti__4_0.xml").read_text()


def scene(east: np.ndarray, south: np.ndarray) -> np.ndarray:
    """A smooth ground pattern with no symmetry (km in, brightness out)."""
    return 100 + 40 * np.sin(1.7 * east + 0.4) * np.cos(1.1 * south) + 25 * np.sin(0.9 * east * south + 1.0) + 8 * east


def test_label_of_a_stitched_image() -> None:
    lab = cassis.parse_label(LABEL)
    assert (lab.lines, lab.samples) == (6458, 9369) and lab.filter == "PAN" and lab.uid == "850086452"
    assert lab.scale_m == pytest.approx(4.9157) and lab.incidence == pytest.approx(64.768)
    assert lab.corners["UL"] == pytest.approx((40.78769, 53.39043)) and lab.corners["LL"] == pytest.approx((40.805225, 53.370078))
    # the framelet is 1920 detector pixels across the track: its long side is about 9.9 km on the ground
    u, v = cassis.framelet_axes(lab.corners)
    assert np.hypot(*u) == pytest.approx(9.88, abs=0.05) and np.hypot(*v) == pytest.approx(1.38, abs=0.05)
    assert abs(float(u @ v)) / (np.hypot(*u) * np.hypot(*v)) < 0.05  # a rectangle


def test_label_without_corners_is_refused() -> None:
    with pytest.raises(ValueError, match="corner"):
        cassis.parse_label(LABEL.replace("Upper Left Corner", "Somewhere"))


def strip(orient: cassis.Orientation, km: float = 0.04) -> tuple[np.ndarray, dict[str, tuple[float, float]], np.ndarray, np.ndarray]:
    """A stitched strip of the scene: framelets 50 lines by 12 samples, each stepped 10 samples and 3 lines on."""
    lines, samples, fl, fs, n = 140, 130, 50, 12, 12
    valid = np.zeros((lines, samples), bool)
    for k in range(n):
        valid[10 + 3 * k:10 + 3 * k + fl, 10 * k:10 * k + fs] = True
    ends = cassis.strip_ends(valid)
    u_hat, v_hat = np.array([-0.6, 0.8]), np.array([-0.8, -0.6])  # ground directions (east, south) of the framelet's sides
    origin = np.array([7.0, 1.0])  # the first framelet's upper left corner, km east and south of the reference
    anchor = cassis.anchor(ends, orient)
    ll, ss = np.mgrid[:lines, :samples]
    ground = origin[:, None, None] + (ll - anchor[0]) * orient.line * km * u_hat[:, None, None] + (ss - anchor[1]) * orient.sample * km * v_hat[:, None, None]
    img = np.where(valid, scene(ground[0], ground[1]), np.nan)
    return img, origin, u_hat, v_hat


def test_strip_ends_finds_the_first_and_last_framelets() -> None:
    valid = np.zeros((140, 130), bool)
    for k in range(12):
        valid[10 + 3 * k:60 + 3 * k, 10 * k:10 * k + 12] = True
    e = cassis.strip_ends(valid)
    assert e["lo"] == (10, 59, 0) and e["hi"] == (43, 92, 121)
    with pytest.raises(ValueError, match="empty"):
        cassis.strip_ends(np.zeros((4, 4), bool))


@pytest.mark.parametrize("orient", cassis.ORIENTATIONS)
def test_place_puts_each_orientation_back_on_the_ground(orient: cassis.Orientation) -> None:
    km = 0.04
    img, origin, u_hat, v_hat = strip(orient, km)
    ends = cassis.strip_ends(np.isfinite(img))
    rows, cols = np.mgrid[:120, :200]
    east, south = cols * km + 2.0, rows * km - 1.0
    got = cassis.place(img, east, south, origin, u_hat, v_hat, cassis.anchor(ends, orient), orient, km)
    ok = np.isfinite(got)
    assert ok.sum() > 2000
    assert np.abs(got[ok] - scene(east[ok], south[ok])).max() < 6.0  # nearest pixel: the scene changes by up to 150 a km
    # another orientation of the same array does not reproduce the ground
    other = next(o for o in cassis.ORIENTATIONS if o != orient and o.first == orient.first)
    bad = cassis.place(img, east, south, origin, u_hat, v_hat, cassis.anchor(ends, other), other, km)
    there = np.isfinite(bad)
    # it shares at most the anchor's row with the right one; anywhere else it shows other ground
    assert there.sum() < 200 or np.abs(bad[there] - scene(east[there], south[there])).mean() > 5.0


def test_masked_shift_recovers_a_known_offset_with_partial_overlap() -> None:
    rng = np.random.default_rng(3)
    full = rng.normal(size=(90, 110))
    full = (full + np.roll(full, 1, 0) + np.roll(full, 1, 1) + np.roll(full, (1, 1), (0, 1))) / 2
    reach = 8
    moving = full.copy()  # the larger frame: the reference padded by reach on each side
    ref = full[reach + 3:reach + 3 + 74, reach - 5:reach - 5 + 94].copy()  # so the true shift is (+3, -5)
    ref[:, :60] = np.nan  # two thirds of the reference has no data
    moving[20:40, 30:50] = np.nan
    dy, dx, r, elsewhere = cassis.masked_shift(moving, ref, reach, min_overlap=200)
    assert (dy, dx) == (3, -5) and r > 0.99 and elsewhere < 0.5
    with pytest.raises(ValueError, match="reach"):
        cassis.masked_shift(moving[:-1], ref, reach)


def test_masked_shift_says_when_nothing_overlaps() -> None:
    a, b = np.full((30, 30), np.nan), np.ones((20, 20))
    assert cassis.masked_shift(a, b, 5, min_overlap=10) is None


def test_comparisons_do_not_depend_on_the_display_stretch() -> None:
    """Each archive image is stretched to 1-255 on its own: gain and offset are unknown, so neither may matter."""
    rng = np.random.default_rng(1)
    albedo = rng.normal(0.2, 0.02, 4000)
    inside = np.arange(4000) < 800
    blue = 0.5 * albedo + rng.normal(0, 0.002, 4000) + np.where(inside, 0.004, 0.0)  # bluer inside by two of its scatter
    nir = albedo + rng.normal(0, 0.002, 4000)
    z = cassis.standardised_difference(nir, inside, ~inside)
    assert z == pytest.approx(cassis.standardised_difference(37.0 * nir + 12.0, inside, ~inside))
    assert abs(z) < 0.15  # no brightness difference was put in
    c = cassis.colour_residual(blue, nir)
    c2 = cassis.colour_residual(900 * blue - 40, 55 * nir + 3)
    assert np.allclose(c, c2, atol=1e-6)
    assert cassis.standardised_difference(c, inside, ~inside) == pytest.approx(1.7, abs=0.35)  # 0.004 over a scatter of 0.0022
    with pytest.raises(ValueError, match="too few"):
        cassis.standardised_difference(nir, inside & False, ~inside)


def test_binned_treats_zero_as_no_data() -> None:
    a = np.array([[0, 0, 4, 6], [0, 8, 2, 0], [5, 5, 0, 0], [5, 5, 0, 0]], np.uint16)
    b = cassis.binned(a, 2)
    assert np.isnan(b[0, 0]) and b[0, 1] == pytest.approx(4.0) and b[1, 0] == 5.0 and np.isnan(b[1, 1])
    with pytest.raises(ValueError, match="factor"):
        cassis.binned(a, 0)


def test_highpass_removes_the_smooth_part_and_keeps_gaps() -> None:
    y, x = np.mgrid[:80, :90].astype(float)
    fine = np.sin(x * 2.1) * np.cos(y * 1.7)
    z = 50 + 0.4 * x - 0.2 * y + fine
    z[10:20, 30:40] = np.nan
    h = cassis.highpass(z, 6.0)
    ok = np.isfinite(h)
    assert not ok[12, 33] and ok[40, 40]
    inner = ok & (x > 15) & (x < 75) & (y > 15) & (y < 65)
    assert np.corrcoef(h[inner], fine[inner])[0, 1] > 0.97 and abs(h[inner].mean()) < 0.1
    with pytest.raises(ValueError, match="sigma"):
        cassis.highpass(z, 0)


@pytest.mark.parametrize("orient", [o for o in cassis.ORIENTATIONS if o.first == "lo"])
def test_search_finds_the_arrangement_and_the_error_of_the_corners(orient: cassis.Orientation) -> None:
    km = 0.04
    rng = np.random.default_rng(5)
    img, origin, u_hat, v_hat = strip(orient, km)
    rows, cols = np.mgrid[:120, :200]
    waves = rng.normal(size=(12, 2)) * 2 * np.pi / 0.3, rng.uniform(0, 6.28, 12)

    def ground_texture(east: np.ndarray, south: np.ndarray) -> np.ndarray:  # detail of 0.3 km the smooth scene lacks
        return scene(east, south) + 3 * sum(np.sin(k[0] * east + k[1] * south + p) for k, p in zip(*waves, strict=True))

    ends = cassis.strip_ends(np.isfinite(img))
    ll, ss = np.mgrid[:img.shape[0], :img.shape[1]]
    at = cassis.anchor(ends, orient)
    g = origin[:, None, None] + (ll - at[0]) * orient.line * km * u_hat[:, None, None] + (ss - at[1]) * orient.sample * km * v_hat[:, None, None]
    img = np.where(np.isfinite(img), ground_texture(g[0], g[1]), np.nan)
    ref = ground_texture((cols + 0.5) * km + 2.0, (rows + 0.5) * km - 1.0)
    # the label's corner is 0.2 km east and 0.12 km north of the truth
    wrong = origin + np.array([0.2, -0.12])
    found = cassis.search(img, km, wrong - np.array([2.0, -1.0]), u_hat, v_hat, ref, reach=8, smooth=5.0, guard=2, min_overlap=300)
    best = found[0]
    assert best.orient == orient and best.r > 0.8 and best.r - max(m.r for m in found[1:]) > 0.3
    assert (best.dy * km, best.dx * km) == pytest.approx((-0.12, 0.2), abs=0.045) and not best.at_edge
    tiles = cassis.tile_means(img, best, (30, 50), tile_km=4 * km)
    ty, tx = np.mgrid[:30, :50]
    want = scene((tx + 0.5) * 4 * km + 2.0, (ty + 0.5) * 4 * km - 1.0)
    ok = np.isfinite(tiles)
    assert ok.sum() > 150 and np.corrcoef(tiles[ok], want[ok])[0, 1] > 0.98


class FlatImage:
    """A map-projected image of 1000 x 400 pixels, 10 m each, with its first pixel at 40 N, 50 E."""

    lines, samples = 1000, 400

    def pixel_to_latlon(self, line: np.ndarray, sample: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = cassis.KM_PER_DEGREE
        return 40.0 - np.asarray(line) * 0.01 / k, 50.0 + np.asarray(sample) * 0.01 / (k * np.cos(np.radians(40.0)))


def test_frame_of_a_projected_image_and_its_reference_grid() -> None:
    fr = cassis.Frame.of(FlatImage())
    assert (fr.height_km, fr.width_km) == pytest.approx((10.0, 4.0))
    e, s = fr.km(40.0 - 1.0 / cassis.KM_PER_DEGREE, 50.0)
    assert (float(e), float(s)) == pytest.approx((0.0, 1.0))
    thumb = np.arange(100 * 40, dtype=float).reshape(100, 40) + 10  # a browse image at a tenth of the size
    ref = fr.reference(thumb, 0.2, dark=8)
    assert ref.shape == (50, 20) and ref[0, 0] == thumb[1, 1] and ref[49, 19] == thumb[99, 39]
    assert fr.tile_km((250, 100)) == pytest.approx((0.04, 0.04))
