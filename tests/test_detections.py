"""Tests for climate.detections."""
import numpy as np
import pytest

from climate.detections import (
    DetectionCatalog,
    classify_detection,
    detection_bands,
    detection_points,
    latitude_rate,
    wilson_interval,
)


def test_latitude_rate_counts_and_fraction() -> None:
    searched = np.array([1.0, 1.5, 2.0, 2.2, 10.0])
    detected = np.array([1.5, 2.2])
    edges = np.array([0.0, 2.0, 4.0])
    res = latitude_rate(searched, detected, edges)
    np.testing.assert_array_equal(res["n_searched"], [2, 2])
    np.testing.assert_array_equal(res["n_detected"], [1, 1])
    np.testing.assert_allclose(res["rate"], [0.5, 0.5])


def test_latitude_rate_empty_bin_is_nan() -> None:
    res = latitude_rate(np.array([0.5]), np.array([]), np.array([0.0, 1.0, 2.0]))
    assert np.isnan(res["rate"][1])


def test_wilson_interval_bounds() -> None:
    lo, hi = wilson_interval(np.array([5]), np.array([10]))
    assert 0 < lo[0] < 0.5 < hi[0] < 1
    lo, hi = wilson_interval(np.array([0]), np.array([0]))
    assert np.isnan(lo[0]) and np.isnan(hi[0])


@pytest.mark.parametrize(
    "comment, expected",
    [("yes", "confirmed"), ("Yes and pretty fine", "confirmed"), ("partially", "confirmed"),
     ("maybe", "maybe"), ("no - image artifact", "rejected"), ("Mostly no", "rejected"), ("", "unvetted")],
)
def test_classify_detection(comment: str, expected: str) -> None:
    assert classify_detection(comment) == expected


@pytest.mark.parametrize(
    "title, expected",
    [("Lobate debris apron in Deuteronilus Mensae", True), ("Lineated valley floor material in terrain north", True),
     ("Concentric crater fill in Utopia", True), ("Crevassed glacier-like forms", True),
     ("Viscous flow feature", True), ("Periglacial survey", False), ("Layers in Aeolis Mensae", False),
     ("Brain terrain in crater fill", False), ("Candidate new impact site", False)],
)
def test_is_glacial_host(title: str, expected: bool) -> None:
    from climate.detections import is_glacial_host

    assert is_glacial_host(title) is expected


def test_latitude_band_per_hemisphere() -> None:
    import numpy as np

    from climate.detections import latitude_band

    lat = np.array([-40.0, -38.0, -36.0, 35.0, 40.0, 45.0, 80.0])
    lo, hi = latitude_band(lat, hemisphere="north", window=(25.0, 60.0), percentiles=(0.0, 100.0))
    assert (lo, hi) == (35.0, 45.0)
    lo, hi = latitude_band(lat, hemisphere="south", window=(25.0, 60.0), percentiles=(0.0, 100.0))
    assert (lo, hi) == (-40.0, -36.0)
    with pytest.raises(ValueError):
        latitude_band(np.array([10.0]), hemisphere="south")


def _catalog() -> DetectionCatalog:
    return DetectionCatalog(
        searched_lat=np.zeros(1), searched_lon=np.zeros(1), searched_glacial=np.zeros(1, bool),
        flagged_lat=np.array([40.0, 41.0, -38.0, -39.0, 45.0]),
        flagged_lon=np.array([10.0, 11.0, 12.0, 13.0, 14.0]),
        flagged_percent=np.array([2.0, 0.01, 0.8, 0.3, 5.0]),
        flagged_name=["a", "b", "c", "d", "e"],
        flagged_glacial=np.zeros(5, bool),
        vetted={"a": "confirmed", "e": "rejected"},
        vetted_lat=np.array([40.0, 42.0, -36.0]), vetted_lon=np.array([10.0, 20.0, 30.0]),
        vetted_label=np.array(["confirmed", "maybe", "rejected"]),
    )


def test_detection_points_keep_every_non_rejected_detection() -> None:
    pts = detection_points(_catalog())
    # confirmed from the vetted table; candidates: unvetted flagged images (any segmentation) + vetted 'maybe'
    assert list(pts.kind) == ["confirmed", "candidate", "candidate", "candidate", "candidate"]
    np.testing.assert_allclose(pts.lat, [40.0, 41.0, -38.0, -39.0, 42.0])
    assert list(pts.strong) == [True, False, True, False, True]
    assert pts.count("candidate", "south") == 2 and pts.count("confirmed", "north") == 1


def test_detection_bands_use_confirmed_and_strong_candidates() -> None:
    pts = detection_points(_catalog())
    bands = detection_bands(pts, percentiles=(0.0, 100.0))
    assert bands["north"] == (40.0, 42.0)  # the weak 41N candidate is left out of the band
    assert bands["south"] == (-38.0, -38.0)
