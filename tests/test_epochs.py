"""Tests for climate.epochs (approximate obliquity time-weighting)."""
import numpy as np
import pytest

from climate.epochs import arcsine_weights, epoch_average


def test_arcsine_weights_sum_to_one_and_are_symmetric() -> None:
    obl = np.array([15.0, 20.0, 25.0, 30.0, 35.0])
    w = arcsine_weights(obl, mean=25.0, amplitude=10.0)
    assert w.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(w, w[::-1])
    assert w[0] > w[2]  # sinusoid spends most time near its extremes


def test_arcsine_weights_exclude_out_of_range() -> None:
    w = arcsine_weights(np.array([10.0, 25.0, 45.0]), mean=25.0, amplitude=5.0)
    assert w[0] == 0 and w[2] == 0 and w[1] == pytest.approx(1.0)


def test_epoch_average() -> None:
    values = np.array([[1.0, 2.0], [3.0, 4.0]])  # obliquity x latitude
    out = epoch_average(values, np.array([0.25, 0.75]))
    np.testing.assert_allclose(out, [2.5, 3.5])
