"""brainterrain.crism: MTRDR labels and geometry, band reads, band depths, tile statistics, overlays (no network)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from brainterrain import crism, pds

# The archive's own label of FRT00016C8D's refined summary-parameter cube (PDS Geosciences, MROCR_4001).
LABEL = (ROOT / "tests" / "fixtures" / "FRT00016C8D_07_SR167J_MTR3.LBL").read_text(
    encoding="latin-1"
)
HIRISE = (ROOT / "tests" / "fixtures" / "ESP_016287_2205_RED.LBL").read_text(
    encoding="latin-1"
)


def test_label_gives_size_and_the_sixty_parameter_names() -> None:
    lab = crism.parse_mtrdr_label(LABEL)
    assert (lab["LINES"], lab["LINE_SAMPLES"], lab["BANDS"]) == (856, 869, 60)
    assert len(lab["bands"]) == 60
    assert lab["bands"][0] == "R770" and "BD1900R2" in lab["bands"]
    assert lab["bands"].index("BD1900_2") == 25  # its place in the label's BAND_NAME


def test_grid_reproduces_the_labels_own_corner_coordinates() -> None:
    """Independent numbers: the label states its latitude and longitude limits separately from the offsets."""
    lab = crism.parse_mtrdr_label(LABEL)
    geo = crism.geometry(lab)
    lat0, lon0 = geo.pixel_to_latlon(0.0, 0.0)
    lat1, lon1 = geo.pixel_to_latlon(float(lab["LINES"]), float(lab["LINE_SAMPLES"]))
    px = 1.0 / lab["MAP_RESOLUTION"]
    assert lat0 == pytest.approx(lab["MAXIMUM_LATITUDE"], abs=1.5 * px)
    assert lat1 == pytest.approx(lab["MINIMUM_LATITUDE"], abs=1.5 * px)
    assert lon0 == pytest.approx(lab["WESTERNMOST_LONGITUDE"] % 360, abs=3 * px)
    assert lon1 == pytest.approx(lab["EASTERNMOST_LONGITUDE"] % 360, abs=3 * px)
    assert crism.pixel_size_m(lab) == pytest.approx(18.0, rel=1e-3)  # MAP_SCALE


def test_read_band_takes_the_right_plane_by_range_or_whole_file() -> None:
    cube = np.arange(3 * 4 * 5, dtype="<f4").reshape(3, 4, 5)
    raw = cube.tobytes()
    calls = []

    def ranged(start: int, stop: int) -> bytes:
        calls.append((start, stop))
        return raw[start:stop]

    for b in range(3):
        np.testing.assert_array_equal(crism.read_band(ranged, b, 4, 5), cube[b])
    assert calls[1] == (80, 160)
    with pytest.raises(ValueError, match="short"):
        crism.read_band(lambda a, b: raw[a : b - 4], 0, 4, 5)


def test_null_becomes_nan() -> None:
    out = crism.clean(np.array([0.01, 65535.0, np.inf], dtype="<f4"))
    assert out[0] == pytest.approx(0.01) and np.isnan(out[1]) and np.isnan(out[2])


def test_bd1900_2_is_zero_on_a_line_and_the_planted_depth_on_a_box() -> None:
    """Viviano-Beck et al. (2014): 0.5 (1 - R1930/RC1930) + 0.5 (1 - R1985/RC1985), continuum 1850-2067."""
    wl = np.arange(1800.0, 2120.0, 6.55)
    cont = 0.2 + 1e-4 * (wl - 1800.0)
    assert crism.bd1900_2(wl, cont[:, None])[0] == pytest.approx(0.0, abs=1e-9)
    spec = cont.copy()
    spec[(wl > 1900) & (wl < 2010)] *= 0.9
    assert crism.bd1900_2(wl, spec[:, None])[0] == pytest.approx(0.10, abs=1e-6)
    # a band at only one of the two centres gives half the depth
    spec = cont.copy()
    spec[(wl > 1910) & (wl < 1950)] *= 0.9
    assert crism.bd1900_2(wl, spec[:, None])[0] == pytest.approx(0.05, abs=1e-6)


def test_bd1930_is_the_first_term_and_kernel_medians_carry_both() -> None:
    """The archive's BD1900_2 band is the 1930 nm term alone; four kernel medians are enough to rebuild both."""
    wl = np.arange(1800.0, 2120.0, 6.55)
    cont = 0.2 + 1e-4 * (wl - 1800.0)
    spec = cont.copy()
    spec[(wl > 1910) & (wl < 1950)] *= 0.9
    rng = np.random.default_rng(1)
    cube = spec[:, None] * (1 + 0.01 * rng.normal(size=(len(wl), 50)))
    assert crism.bd1930(wl, spec[:, None])[0] == pytest.approx(0.10, abs=1e-6)
    late = 0.5 * crism.band_depth(wl, cube, 1985, 1850, 2067)
    np.testing.assert_allclose(crism.bd1900_2(wl, cube), 0.5 * crism.bd1930(wl, cube) + late, rtol=0, atol=1e-12)
    wk, planes = crism.kernel_stack(wl, cube, crism.KERNELS_1900)
    assert planes.shape == (4, 50) and list(np.round(wk)) == sorted(np.round(wk))
    np.testing.assert_allclose(crism.bd1930(wk, planes, width=1), crism.bd1930(wl, cube), atol=1e-12)
    np.testing.assert_allclose(crism.bd1900_2(wk, planes, width=1), crism.bd1900_2(wl, cube), atol=1e-12)


def test_band_depth_matches_a_gaussian_absorption() -> None:
    wl = np.linspace(2000.0, 2400.0, 401)
    cont = 0.3 - 5e-5 * (wl - 2000.0)
    spec = cont * (1 - 0.04 * np.exp(-0.5 * ((wl - 2210.0) / 15.0) ** 2))
    d = crism.band_depth(wl, spec[:, None], 2210.0, 2165.0, 2290.0, width=1)[0]
    left = 0.04 * np.exp(-0.5 * (45.0 / 15.0) ** 2)  # the wing still absorbs a little
    assert d == pytest.approx(0.04, abs=left + 1e-4)


def test_tile_means_put_points_in_their_tiles() -> None:
    geo = pds.HiriseGeometry.from_label(HIRISE)
    shape = (3, 2)
    i, j = np.mgrid[0:3, 0:2]
    lat, lon = geo.pixel_to_latlon((i + 0.5) * 512, (j + 0.5) * 512)
    vals = (10 * i + j).astype(float)
    mean, n = crism.tile_means(geo, shape, lat.ravel(), lon.ravel(), vals.ravel())
    np.testing.assert_allclose(mean, vals)
    np.testing.assert_array_equal(n, 1)
    mean, n = crism.tile_means(geo, shape, lat.ravel()[:1], lon.ravel()[:1], vals.ravel()[:1])
    assert n.sum() == 1 and np.isnan(mean[2, 1])


def test_expected_pixels_per_tile() -> None:
    geo = pds.HiriseGeometry.from_label(HIRISE)
    lab = crism.parse_mtrdr_label(LABEL)
    tile_m = 512 * geo.label["MAP_SCALE"]
    assert crism.expected_pixels(geo, lab) == pytest.approx((tile_m / 18.0) ** 2, rel=1e-3)


def test_planted_difference_is_found_and_none_is_not() -> None:
    rng = np.random.default_rng(1)
    shape = (40, 12)
    brain = np.zeros(shape, bool)
    brain[10:25, 3:9] = True
    valid = np.ones(shape, bool)
    base = rng.normal(0.005, 0.001, shape)
    r = crism.inside_outside(base + 0.004 * brain, brain, valid)
    assert r["inside"] - r["outside"] == pytest.approx(0.004, abs=0.001)
    lo, _, hi = crism.moved_mask(base + 0.004 * brain, brain, valid)
    assert r["inside"] > hi
    r0 = crism.inside_outside(base, brain, valid)
    lo, _, hi = crism.moved_mask(base, brain, valid)
    assert lo <= r0["inside"] <= hi
    assert crism.inside_outside(base, brain, np.zeros(shape, bool)) is None


def test_albedo_residual_removes_brightness_only() -> None:
    rng = np.random.default_rng(2)
    shape = (30, 10)
    brain = np.zeros(shape, bool)
    brain[5:15, 2:7] = True
    valid = np.ones(shape, bool)
    r770 = rng.normal(0.25, 0.02, shape) + 0.03 * brain
    bd = 0.002 + 0.05 * (r770 - 0.25)
    r = crism.inside_outside(crism.albedo_residual(bd, r770, valid), brain, valid)
    assert abs(r["inside"] - r["outside"]) < 1e-9
    r = crism.inside_outside(
        crism.albedo_residual(bd + 0.003 * brain, r770, valid), brain, valid
    )
    assert r["inside"] - r["outside"] > 0.001


def test_polygon_share_of_overlapping_squares() -> None:
    a = [(0, 0), (2, 0), (2, 2), (0, 2)]
    assert crism.polygon_share(a, [(1, -1), (5, -1), (5, 5), (1, 5)]) == pytest.approx(0.5, abs=0.01)
    assert crism.polygon_share(a, [(3, 3), (4, 3), (4, 4), (3, 4)]) == 0.0
    assert crism.polygon_share(a, [(-1, -1), (3, -1), (3, 3), (-1, 3)]) == 1.0
    assert crism.parse_wkt_polygon("POLYGON ((1 2, 3 4.5, 5 6, 1 2))")[1] == (3.0, 4.5)


def test_resample_reads_the_crism_pixel_under_each_cell() -> None:
    """A CRISM image that holds its own latitude comes back as each overlay cell's latitude, NaN off the scene."""
    geo = pds.HiriseGeometry.from_label(HIRISE)
    hl = geo.label
    lab = crism.parse_mtrdr_label(LABEL)
    # an MTRDR-like grid laid over the HiRISE image's northern half
    lab = dict(lab)
    res = lab["MAP_RESOLUTION"]
    lab["CENTER_LATITUDE"] = 40.0
    lab["LINE_PROJECTION_OFFSET"] = hl["MAXIMUM_LATITUDE"] * res
    mid = 0.5 * (hl["WESTERNMOST_LONGITUDE"] + hl["EASTERNMOST_LONGITUDE"])
    lab["CENTER_LONGITUDE"] = mid
    lab["SAMPLE_PROJECTION_OFFSET"] = 400.0
    lab["LINES"] = int((hl["MAXIMUM_LATITUDE"] - hl["MINIMUM_LATITUDE"]) * res / 2)
    lab["LINE_SAMPLES"] = 800
    cg = crism.geometry(lab)
    r, c = np.mgrid[0 : lab["LINES"], 0:800]
    image, _ = cg.pixel_to_latlon(r + 0.5, c + 0.5)
    shape = (geo.lines // 512, geo.samples // 512)
    out = crism.resample_to_grid(image, cg, geo, shape, sub=2)
    assert out.shape == (2 * shape[0], 2 * shape[1])
    i, j = np.mgrid[0 : out.shape[0], 0 : out.shape[1]]
    lat, _ = geo.pixel_to_latlon((i + 0.5) * 256, (j + 0.5) * 256)
    ok = np.isfinite(out)
    assert 0.3 < ok.mean() < 0.6  # the northern half only
    np.testing.assert_allclose(out[ok], lat[ok], atol=1.0 / res)
    assert np.isnan(out[-1]).all()


def test_overlay_bytes_round_trip() -> None:
    v = np.array([[-0.02, 0.0, 0.01, 0.5, np.nan]])
    b = crism.to_bytes(v, -0.01, 0.03)
    assert b.dtype == np.uint8 and b[0, 4] == 255 and b[0, 0] == 0 and b[0, 3] == 254
    back = crism.from_bytes(b, -0.01, 0.03)
    assert np.isnan(back[0, 4])
    assert back[0, 1] == pytest.approx(0.0, abs=0.04 / 254) and back[0, 2] == pytest.approx(0.01, abs=0.04 / 254)
    with pytest.raises(ValueError):
        crism.to_bytes(v, 1.0, 1.0)
