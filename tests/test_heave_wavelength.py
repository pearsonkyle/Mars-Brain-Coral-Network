"""Tests for site/scripts/heave_wavelength.py: model fields reduced to measurable numbers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "site" / "scripts"))

import heave_wavelength as hw


def stripes(n: int, wavelength_px: float) -> np.ndarray:
    x = np.arange(n)
    return np.tile(np.round(5 + 5 * np.cos(2 * np.pi * x / wavelength_px)), (n, 1)).astype(np.uint8)


def fake_estimator(img: np.ndarray, pixel_m: float, **_: float) -> SimpleNamespace:
    """Wavelength of the strongest Fourier line along x: enough to check the plumbing."""
    power = np.abs(np.fft.rfft(img.mean(axis=0) - img.mean())) ** 2
    k = int(np.argmax(power[1:]) + 1)
    return SimpleNamespace(wavelength_m=img.shape[1] * pixel_m / k, anisotropy=1.0, width_rel=0.1, significant=True)


def write_fields(folder: Path) -> None:
    rows = []
    for seed, lam in ((1, 32.0), (2, 32.0)):
        for it, scale in ((30, 1.0), (300, 2.0)):
            name = f"net-f20-seed{seed}-it{it}.u8"
            (folder / name).write_bytes(stripes(256, lam * scale).tobytes())
            rows.append({"case": "net-f20", "fill": 0.2, "confined": True, "slope_deg": 0, "seed": seed, "iterations": it,
                         "file": name, "stone_area": 0.3, "connectivity": -0.5, "sorted": 0.9, "pattern": "polygons"})
    (folder / "manifest.json").write_text(json.dumps({"grid": 256, "layer_cells": 10, "rows": rows}))


def test_fields_are_measured_in_layers(tmp_path: Path) -> None:
    write_fields(tmp_path)
    table = hw.measure_fields(tmp_path, fake_estimator)
    by = {(r["case"], r["iterations"]): r for r in hw.by_case(table)}
    # 32 px stripes on a 10 px layer: 3.2 layers; 64 px: 6.4.
    assert by[("net-f20", 30)]["wavelength_over_layer"] == pytest.approx(3.2, rel=1e-6)
    assert by[("net-f20", 300)]["wavelength_over_layer"] == pytest.approx(6.4, rel=1e-6)
    assert by[("net-f20", 300)]["relief_over_wavelength"] == pytest.approx(0.3 / 6.4, rel=1e-3)
    assert by[("net-f20", 30)]["seeds"] == 2


def test_a_missing_field_is_reported(tmp_path: Path) -> None:
    write_fields(tmp_path)
    (tmp_path / "net-f20-seed1-it30.u8").unlink()
    with pytest.raises(FileNotFoundError, match="net-f20-seed1-it30"):
        hw.measure_fields(tmp_path, fake_estimator)


def test_coarsening_exponent() -> None:
    rows = [{"case": "a", "iterations": it, "wavelength_over_layer": 2.0 * it**0.25} for it in (30, 100, 300, 600)]
    assert hw.coarsening(rows, "a", from_iterations=30) == pytest.approx(0.25, abs=1e-6)
    with pytest.raises(ValueError, match="stages"):
        hw.coarsening(rows, "a", from_iterations=500)


def test_layer_from_a_measured_wavelength() -> None:
    assert hw.layer_for(20.0, 2.5) == pytest.approx(8.0)
    with pytest.raises(ValueError, match="positive"):
        hw.layer_for(-1.0, 2.5)


def test_verdicts_follow_the_measurement_error() -> None:
    assert hw.verdict(model=(0.55, 0.60), measured=0.59, error=0.03) == "agrees"
    assert hw.verdict(model=(0.90, 0.92), measured=0.52, error=0.05) == "differs"
    # A model range that the measurement's error bar cannot tell from its neighbours.
    assert hw.verdict(model=(0.50, 0.60), measured=0.66, error=0.05) == "within 2 errors"
    assert hw.verdict(model=(1.0, 2.0), measured=None, error=None) == "not measured"


def test_factor_needed_to_see_a_change() -> None:
    # Wavelength grows as iterations^0.25: a 10% change needs 1.1^(1/0.25) = 1.46 times the heave.
    assert hw.factor_to_resolve(0.25, 0.10) == pytest.approx(1.1**4, rel=1e-9)
    assert hw.factor_to_resolve(0.0, 0.10) == float("inf")


def test_real_estimator_on_stripes() -> None:
    measure = pytest.importorskip("cellsize.measure", reason="the cell size estimator is on another branch")
    r = measure.measure_wavelength(stripes(256, 32.0).astype(float), 0.1, lam_min=0.5, lam_max=8.0)
    assert r.wavelength_m == pytest.approx(3.2, rel=0.05)
