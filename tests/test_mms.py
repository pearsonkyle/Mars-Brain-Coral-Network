"""brainterrain.mms: Tianwen-1 MMS Level 2B strips against the classifier's tile mask."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from brainterrain import mms

# Three rows of a real GEO file (orbit 01073, 2022-04-09): time, line, sample, longitude, latitude, angles.
GEO = (
    "2022-04-09T21:50:58.351000Z      2    1   50.064141  -50.977939   43.298  331.533    7.238   98.835   47.961 \n"
    "2022-04-09T21:50:58.351000Z      2   17   50.388086  -51.011546   43.426  331.109    6.120   98.463   47.339 \n"
    "2022-04-09T21:50:58.351000Z      2   33   50.712387  -51.043072   43.552  330.685    4.999   98.110   46.725 \n"
)


def test_geo_rows_of_the_archive_file() -> None:
    g = mms.parse_geo(GEO)
    assert g["line"].tolist() == [2, 2, 2] and g["sample"].tolist() == [1, 17, 33]
    assert g["lon"][1] == pytest.approx(50.388086) and g["lat"][2] == pytest.approx(-51.043072)
    assert g["incidence"][0] == pytest.approx(43.298)
    with pytest.raises(ValueError, match="10 columns"):
        mms.parse_geo("2022-04-09T21:50:58Z 2 1 50.0\n")


def test_cube_lines_from_the_file_size() -> None:
    assert mms.cube_lines(475357284) == 24961  # the label's own numbers for orbit 01073
    with pytest.raises(ValueError, match="whole number"):
        mms.cube_lines(475357285)


def test_affine_recovers_a_planted_mapping() -> None:
    rng = np.random.default_rng(1)
    x, y = rng.uniform(0, 5000, 300), rng.uniform(0, 9000, 300)
    line, sample = 100 + 0.01 * y + 0.002 * x, 50 + 0.003 * x - 0.0005 * y
    fit = mms.fit_affine(y, x, line, sample)
    ml, ms = fit.apply([4500.0], [2500.0])
    assert ml[0] == pytest.approx(100 + 45 + 5) and ms[0] == pytest.approx(50 + 7.5 - 2.25)
    assert fit.rms_line < 1e-9 and fit.rms_sample < 1e-9


def test_pixel_shares_count_tiles_per_pixel() -> None:
    line = np.array([10, 10, 10, 10, 11, 11, 300])
    sample = np.array([5, 5, 5, 5, 5, 5, 5])
    brain = np.array([1, 1, 0, 0, 1, 0, 1], bool)
    valid = np.array([1, 1, 1, 0, 1, 1, 1], bool)
    out = mms.pixel_shares(line, sample, brain, valid, first_line=2, n_lines=100)
    assert out["line"].tolist() == [10, 11] and out["tiles"].tolist() == [3, 2]  # line 300 is past the cube
    assert out["share"].tolist() == pytest.approx([2 / 3, 0.5])


def test_share_slope_finds_a_planted_colour_difference_and_not_brightness() -> None:
    rng = np.random.default_rng(2)
    share = rng.uniform(0, 1, 400)
    base = np.linspace(10, 30, 23)
    light = rng.uniform(0.8, 1.2, 400)  # shading: scales every band alike
    spectra = light[:, None] * base[None, :] * (1 + 0.001 * rng.normal(size=(400, 23)))
    spectra[:, 3] *= 1 + 0.02 * share  # band 3 is 2% stronger on pure brain coral
    out = mms.share_slope(share, spectra)
    assert out["colour"][3] == pytest.approx(0.02 * 22 / 23, abs=0.002)
    others = np.delete(out["colour"], 3)
    assert np.abs(others - (-0.02 / 23)).max() < 0.002  # the rest drop by the share of the mean
    assert abs(out["brightness"]) < 0.03


def test_best_shift_finds_a_planted_displacement() -> None:
    rng = np.random.default_rng(3)
    scene = rng.normal(size=(60, 30))
    line, sample = np.mgrid[10:50, 8:22]
    reference = scene[line + 3, sample - 2].ravel()  # samples count from 1: 3 lines on and 1 sample back
    out = mms.best_shift(line.ravel(), sample.ravel(), reference, scene, first_line=0, reach=(6, 3))
    assert (out["dline"], out["dsample"]) == (3, -1) and out["r"] > 0.99 and out["r_elsewhere"] < 0.5


def test_aux_gives_the_line_of_each_cube_row_and_gaps_become_empty_rows() -> None:
    aux = (
        "0x36 0x00 0x00 0x00     2 25.680 0x0f 0x01 0x03  -28.171  -29.844  -33.054 0x00 2022-04-09T21:50:58.351000Z   761.528 0x00\n"
        "0x36 0x00 0x00 0x00     3 25.680 0x0f 0x01 0x03  -28.171  -29.844  -33.054 0x00 2022-04-09T21:50:58.414000Z   761.528 0x00\n"
        "0x36 0x00 0x00 0x00     5 25.680 0x0f 0x01 0x03  -28.171  -29.416  -33.054 0x00 2022-04-09T21:50:58.539000Z   761.528 0x00\n"
    )
    lines, modes = mms.aux_lines(aux)
    assert lines.tolist() == [2, 3, 5] and modes == {"0x36"}
    rows = np.arange(3 * 2 * 4, dtype=float).reshape(3, 2, 4)
    out, first = mms.by_line(rows, lines)
    assert first == 2 and out.shape == (4, 2, 4)
    assert np.isnan(out[2]).all() and np.array_equal(out[3], rows[2]) and np.array_equal(out[0], rows[0])
    with pytest.raises(ValueError, match="one line number per row"):
        mms.by_line(rows, lines[:2])
