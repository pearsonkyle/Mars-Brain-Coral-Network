"""Tests for cellsize.measure: the dominant wavelength of a brain coral patch.

The references are patterns whose spacing is known by construction: plane waves (exact), a
labyrinth made from band-limited noise around a chosen wavenumber, the same labyrinth seen as a
shaded relief under a low sun with a red-noise surface added, and hexagonal cells, whose dominant
Fourier wavelength is the row spacing, sqrt(3)/2 of the centre spacing.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellsize import measure as m


def plane_wave(
    n: int, dx: float, lam: float, angle_deg: float, phase: float = 0.3
) -> np.ndarray:
    y, x = np.mgrid[0:n, 0:n] * dx
    t = math.radians(angle_deg)
    return np.cos(2 * np.pi * (x * math.cos(t) + y * math.sin(t)) / lam + phase)


def ring_noise(
    n: int, dx: float, lam: float, rel_width: float, seed: int
) -> np.ndarray:
    """Gaussian noise filtered to a ring at 1/lam (cycles per metre) of relative width rel_width."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n, dx)
    kr = np.hypot(*np.meshgrid(k, k, indexing="ij"))
    k0 = 1.0 / lam
    f = np.fft.fft2(rng.normal(size=(n, n))) * np.exp(
        -0.5 * ((kr - k0) / (rel_width * k0)) ** 2
    )
    out = np.fft.ifft2(f).real
    return out / out.std()


def labyrinth(n: int, dx: float, lam: float, seed: int = 0) -> np.ndarray:
    """Ridges and troughs: band-limited noise pushed toward two levels, as in a sorted labyrinth."""
    return np.tanh(2.5 * ring_noise(n, dx, lam, 0.12, seed))


def red_noise(n: int, dx: float, beta: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n, dx)
    kr = np.hypot(*np.meshgrid(k, k, indexing="ij"))
    kr[0, 0] = np.inf
    out = np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * kr ** (-beta / 2)).real
    return out / out.std()


def shade(
    z: np.ndarray, dx: float, incidence_deg: float, azimuth_deg: float
) -> np.ndarray:
    """Lambertian brightness of a height field z (metres), sun azimuth clockwise from north (row 0)."""
    dzdy, dzdx = np.gradient(z, dx)
    i, a = math.radians(incidence_deg), math.radians(azimuth_deg)
    # Rows run south, columns east: north is -y.
    sun = np.array([math.sin(i) * math.sin(a), -math.sin(i) * math.cos(a), math.cos(i)])
    nrm = np.stack([-dzdx, -dzdy, np.ones_like(z)])
    nrm /= np.linalg.norm(nrm, axis=0)
    return np.clip(np.tensordot(sun, nrm, axes=1), 0, None)


def hexagonal_cells(n: int, dx: float, spacing: float) -> np.ndarray:
    """Distance to the nearest cell centre on a hexagonal lattice: low centres, ridges between."""
    y, x = np.mgrid[0:n, 0:n] * dx
    a1 = np.array([spacing, 0.0])
    a2 = np.array([spacing / 2, spacing * math.sqrt(3) / 2])
    best = np.full((n, n), np.inf)
    span = int(n * dx / spacing) + 3
    for i in range(-2, span):
        for j in range(-2, span):
            cx, cy = i * a1 + j * a2
            best = np.minimum(best, np.hypot(x - cx, y - cy))
    return best


@pytest.mark.parametrize("lam", [4.0, 7.5, 10.0, 15.0, 25.0])
@pytest.mark.parametrize("angle", [0.0, 33.0, 90.0])
def test_plane_wave_exact(lam: float, angle: float) -> None:
    r = m.measure_wavelength(plane_wave(512, 0.5, lam, angle), 0.5)
    assert r.wavelength_m == pytest.approx(lam, rel=0.02)
    assert r.significant


@pytest.mark.parametrize("dx", [0.25, 0.5])
@pytest.mark.parametrize("lam", [6.0, 10.0, 14.0])
def test_labyrinth(dx: float, lam: float) -> None:
    n = round(256 / dx)
    vals = [
        m.measure_wavelength(labyrinth(n, dx, lam, seed), dx).wavelength_m
        for seed in range(3)
    ]
    assert np.median(vals) == pytest.approx(lam, rel=0.05)


@pytest.mark.parametrize("incidence", [45.0, 70.0])
def test_shaded_labyrinth_on_rough_surface(incidence: float) -> None:
    dx, lam, n = 0.25, 10.0, 1024
    vals = []
    for seed in range(3):
        z = 0.8 * labyrinth(n, dx, lam, seed) + 1.5 * red_noise(n, dx, 3.0, seed + 10)
        img = shade(z, dx, incidence, 220.0)
        img = img + np.random.default_rng(seed).normal(0, 0.02, img.shape)
        r = m.measure_wavelength(img, dx)
        assert r.significant
        vals.append(r.wavelength_m)
    assert np.median(vals) == pytest.approx(lam, rel=0.08)


def test_hexagonal_cells_row_spacing() -> None:
    dx, d = 0.5, 12.0
    r = m.measure_wavelength(hexagonal_cells(512, dx, d), dx)
    assert r.wavelength_m == pytest.approx(d * math.sqrt(3) / 2, rel=0.04)
    assert r.cell_spacing_hex_m == pytest.approx(d, rel=0.04)


def test_no_pattern_is_not_significant() -> None:
    dx = 0.25
    for seed in range(4):
        rough = red_noise(1024, dx, 3.0, seed) + 0.05 * np.random.default_rng(
            seed
        ).normal(size=(1024, 1024))
        assert not m.measure_wavelength(rough, dx).significant


def test_anisotropy_of_stripes_and_labyrinth() -> None:
    stripes = m.measure_wavelength(plane_wave(512, 0.5, 10.0, 30.0), 0.5)
    maze = m.measure_wavelength(labyrinth(512, 0.5, 10.0, 1), 0.5)
    assert stripes.anisotropy > 0.8
    assert maze.anisotropy < 0.4
    # Wave vector at 30 deg from the column axis toward rows (south), i.e. azimuth 120 deg (mod 180).
    assert stripes.orientation_deg == pytest.approx(120.0, abs=3.0)


@pytest.mark.parametrize("lam", [6.0, 10.0, 14.0])
def test_autocorrelation_agrees(lam: float) -> None:
    dx = 0.25
    img = labyrinth(1024, dx, lam, 2)
    assert m.autocorrelation_wavelength(img, dx) == pytest.approx(lam, rel=0.06)
    assert m.autocorrelation_wavelength(
        plane_wave(512, 0.5, lam, 20.0), 0.5
    ) == pytest.approx(lam, rel=0.03)


def test_radial_spectrum_parseval() -> None:
    img = np.random.default_rng(3).normal(size=(256, 256))
    k, p, counts = m.radial_spectrum(img, 0.5, window=False)
    total = np.sum(np.abs(np.fft.fft2(img - img.mean())) ** 2)
    # Bins below the Nyquist circle hold everything but the corners; with counts they add back up.
    assert np.sum(p * counts) == pytest.approx(total, rel=0.25)
    assert np.all(np.diff(k) > 0)


def test_valid_fraction_and_input_checks() -> None:
    img = plane_wave(256, 0.5, 8.0, 10.0)
    with pytest.raises(ValueError, match="pixel"):
        m.measure_wavelength(img, 0.0)
    with pytest.raises(ValueError, match="square"):
        m.measure_wavelength(img[:, :200], 0.5)
    with pytest.raises(ValueError, match="small"):
        m.measure_wavelength(img[:32, :32], 0.5)
    with pytest.raises(ValueError, match="finite"):
        bad = img.copy()
        bad[3, 3] = np.nan
        m.measure_wavelength(bad, 0.5)
    with pytest.raises(ValueError, match="range"):
        m.measure_wavelength(img, 0.5, lam_min=20.0, lam_max=10.0)


# --- Window choice on the classifier mask ---

from cellsize import windows as wn


def test_candidate_blocks_need_full_squares() -> None:
    mask = np.zeros((6, 6), dtype=np.uint8)
    mask[1:4, 1:3] = 255  # 3 rows x 2 cols: two 2x2 blocks, at (1,1) and (2,1)
    mask[5, 5] = 255
    got = {tuple(p) for p in wn.candidate_blocks(mask, 2)}
    assert got == {(1, 1), (2, 1)}
    assert len(wn.candidate_blocks(mask, 1)) == 7
    assert len(wn.candidate_blocks(mask[:1, :1], 2)) == 0


def test_spread_blocks_do_not_overlap_and_reach_apart() -> None:
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[2:12, 2:12] = 255
    mask[30:38, 28:38] = 255
    pts = wn.candidate_blocks(mask, 2)
    chosen = wn.spread(pts, 6, 2, seed=1)
    assert len(chosen) == 6
    for i, a in enumerate(chosen):
        for b in chosen[i + 1 :]:
            assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) >= 2
    # Both patches of brain coral get windows.
    assert any(r < 15 for r, _ in chosen) and any(r > 25 for r, _ in chosen)
    assert wn.full_res_region((3, 5), 2) == (1536, 2560, 2560, 3584)


def test_spread_stops_when_space_runs_out() -> None:
    mask = np.full((3, 3), 255, dtype=np.uint8)
    assert len(wn.spread(wn.candidate_blocks(mask, 2), 10, 2)) == 1


@pytest.mark.parametrize("lam", [6.0, 10.0, 14.0])
def test_excess_peak_on_labyrinth(lam: float) -> None:
    vals = [
        m.measure_wavelength(labyrinth(1024, 0.25, lam, s), 0.25).excess_wavelength_m
        for s in range(3)
    ]
    assert np.median(vals) == pytest.approx(lam, rel=0.06)


def test_bin_patch_averages_blocks() -> None:
    a = np.arange(16, dtype=float).reshape(4, 4)
    b = m.bin_patch(a, 2)
    assert b.shape == (2, 2)
    assert b[0, 0] == pytest.approx((0 + 1 + 4 + 5) / 4)
    assert b.mean() == pytest.approx(a.mean())
    assert m.bin_patch(a, 1) is a
    with pytest.raises(ValueError, match="factor"):
        m.bin_patch(a, 3)


@pytest.mark.parametrize("factor", [2, 4])
def test_binned_shaded_labyrinth_keeps_its_wavelength(factor: int) -> None:
    # The resolution check bins 0.25 m windows to 0.5 and 1 m: on a pattern of known
    # wavelength the measurement must not move with the pixel scale.
    dx, lam, n = 0.25, 20.0, 1024
    vals = []
    for seed in range(3):
        z = 0.8 * labyrinth(n, dx, lam, seed) + 1.5 * red_noise(n, dx, 3.0, seed + 10)
        img = shade(z, dx, 60.0, 220.0) + np.random.default_rng(seed).normal(
            0, 0.02, (n, n)
        )
        vals.append(
            m.measure_wavelength(m.bin_patch(img, factor), dx * factor).wavelength_m
        )
    assert np.median(vals) == pytest.approx(lam, rel=0.08)


def test_resolution_summary_pairs_windows_significant_at_both_scales() -> None:
    from cellsize import resolution as res

    rows = [
        {
            "id": "a",
            "wavelength_m_1": "20",
            "wavelength_m_2": "22",
            "wavelength_m_4": "",
        },
        {
            "id": "a",
            "wavelength_m_1": "10",
            "wavelength_m_2": "10",
            "wavelength_m_4": "12",
        },
        {
            "id": "b",
            "wavelength_m_1": "",
            "wavelength_m_2": "30",
            "wavelength_m_4": "30",
        },
    ]
    s = res.summarise(rows)
    assert s["images"] == 2 and s["windows"] == 3
    assert s["binned_0.5m"]["n"] == 2
    assert s["binned_0.5m"]["median_ratio"] == pytest.approx(1.05)
    assert s["binned_1m"] == {"n": 1, "median_ratio": 1.2, "p16": 1.2, "p84": 1.2}
    assert s["lost_at_1m"] == 1


def test_outside_blocks_are_clear_of_brain_coral_and_near_it() -> None:
    mask = np.zeros((30, 30), dtype=np.uint8)
    mask[10:14, 10:14] = 255
    got = wn.outside_blocks(mask, 2, max_dist=4)
    assert len(got)
    for r, c in got:
        assert not mask[r : r + 2, c : c + 2].any()
        # Within 4 tiles of a brain coral tile (Chebyshev distance between blocks and tiles).
        rr, cc = np.nonzero(mask)
        d = np.maximum(
            np.abs(rr[:, None] - np.arange(r, r + 2)[None]).min(1),
            np.abs(cc[:, None] - np.arange(c, c + 2)[None]).min(1),
        )
        assert d.min() <= 4
    far = {(r, c) for r, c in got if r > 20 or c > 20}
    assert not far
    assert len(wn.outside_blocks(np.zeros((5, 5)), 2, max_dist=4)) == 0


# --- Relief of the pattern from a terrain model ---


@pytest.mark.parametrize("lam", [12.0, 20.0, 30.0])
def test_ring_relief_of_a_plane_wave(lam: float) -> None:
    amp = 0.7  # metres: crest to trough 1.4 m
    z = (
        amp * plane_wave(256, 1.0, lam, 25.0) + 0.02 * np.arange(256)[None, :]
    )  # plus a regional tilt
    r = m.ring_relief(z, 1.0, lam)
    assert r.relief_m == pytest.approx(2 * amp, rel=0.05)
    assert r.rms_m == pytest.approx(amp / math.sqrt(2), rel=0.05)


def test_ring_relief_ignores_other_scales() -> None:
    lam, amp = 20.0, 0.5
    rough = red_noise(256, 1.0, 3.0, 4)
    rough = rough / rough.std() * 0.05  # 5 cm of fine and broad roughness
    long = 3.0 * plane_wave(256, 1.0, 180.0, 70.0)  # a 3 m swell 180 m long
    r = m.ring_relief(amp * plane_wave(256, 1.0, lam, 10.0) + rough + long, 1.0, lam)
    assert r.relief_m == pytest.approx(2 * amp, rel=0.1)


def test_ring_relief_of_a_labyrinth_matches_its_band() -> None:
    lam = 18.0
    z = 0.4 * labyrinth(256, 1.0, lam, 3)
    r = m.ring_relief(z, 1.0, lam)
    # Most of a labyrinth's variance lies within a factor of two of its wavelength.
    c = z[64:192, 64:192]
    assert r.rms_m == pytest.approx(float(c.std()), rel=0.15)
    with pytest.raises(ValueError, match="wavelength"):
        m.ring_relief(z, 1.0, 0.5)


# --- comparison with the frost heave model and the site export (cellsize/analyze.py) ---------------

from cellsize import analyze as an


def _obs() -> dict:
    case = {
        "slope_deg": 0,
        "ring_width": 0.3,
        "fourier_anisotropy": 0.1,
        "wavelength_over_layer": 1.5,
    }
    return {
        "cases": [
            {**case, "iterations": 10, "relief_over_wavelength": 0.9},
            {**case, "iterations": 600, "relief_over_wavelength": 0.2},
            {
                **case,
                "iterations": 600,
                "relief_over_wavelength": 0.16,
                "wavelength_over_layer": 1.8,
            },
            {**case, "iterations": 600, "slope_deg": 10, "relief_over_wavelength": 5.0},
        ],
        "derived": {
            "layer_m": {"median": 12.0, "p10": 9.0, "p90": 15.0},
            "sorted_relief_m": 3.5,
            "wavelength_gain_per_tenfold_sorting": 1.237,
        },
        "comparison": [
            {
                "quantity": "Spread of wavelength between images",
                "model": [1.0, 1.4],
                "measured": 1.57,
            }
        ],
    }


def test_heave_comparison_reads_the_last_stage_on_level_ground_only() -> None:
    import pandas as pd

    win = pd.DataFrame(
        {"significant": [True, True, False], "width_rel": [0.3, 0.4, 9.0]}
    )
    s = {
        "dtm": {
            "dtm_anisotropy": {"median": 0.24},
            "aspect_relief_over_wavelength": {"median": 0.067},
            "relief_m": {"median": 1.36},
        }
    }
    h = an.heave_comparison(_obs(), win, s)
    assert h["iterations"] == 600 and h["cases"] == 2
    assert h["wavelength_over_layer"] == [1.5, 1.8]
    rows = {r["quantity"]: r for r in h["rows"]}
    assert rows["Relief ÷ wavelength"]["model"] == [0.16, 0.2]
    assert rows["Relief ÷ wavelength"]["measured"] == 0.067
    assert rows["Ring width (half width ÷ peak wavenumber)"][
        "measured"
    ] == pytest.approx(0.35)
    assert rows["Anisotropy on level ground"]["measured"] == 0.24
    s2 = {"spearman": {"ci_0_1": {"rho": -0.59}}, "heave": h}
    text = "\n".join(
        an.heave_section(
            {**s2, "dtm": {"whole_window_over_band": 3.6, "whole_window_aspect": 0.25}}
        )
    )
    assert "12.0 m" in text and "| 3.5 |" in text and "by 24%" in text
    assert "relief ÷ wavelength 0.067 against the model's 0.16–0.2" in text


def test_web_export_keeps_measured_images_and_finite_numbers(tmp_path: Path) -> None:
    import json

    import pandas as pd

    row = {
        "id": "A",
        "lat": 40.0,
        "lon360": 10.0,
        "region": "R",
        "wavelength_m": 20.0,
        "wavelength_q25": 18.0,
        "wavelength_q75": 22.0,
        "n_ring": 8,
        "elev_m": -3000.0,
        "ci_0_1": 0.3,
        "slope_deg_2km": 1.0,
        "pixel_m": 0.25,
        "incidence_deg": 50.0,
        "measured": True,
    }
    img = pd.DataFrame(
        [
            row,
            {**row, "id": "B", "measured": False},
            {**row, "id": "C", "ci_0_1": float("nan")},
        ]
    )
    win = pd.DataFrame({"significant": [True, False], "wavelength_m": [19.987, 3.0]})
    out = tmp_path / "c.json"
    an.web_export(img, win, {"images": 3}, out)
    d = json.loads(out.read_text())
    assert [r["id"] for r in d["images"]] == ["A", "C"]
    assert d["images"][1]["ci_0_1"] is None
    assert d["window_wavelengths"] == [19.99]
    assert d["summary"]["images"] == 3 and d["summary"]["heave"] is None
