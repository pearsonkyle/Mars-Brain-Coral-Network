"""brainterrain.cells.fine_ring: a second, finer ring below the cells (small polygons inside larger ones).

References with known content: a smooth 12 m pattern alone over red noise (no fine ring: the band's top
edge only sees the main ring's flank), a 20 m labyrinth with a 4 m one added at a third of its amplitude (a
fine ring at 4 m), and red noise alone (nothing). A sharp-edged labyrinth's harmonics can make a ring in the
band with no finer pattern at all: the last test keeps that caveat on record.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from brainterrain import cells

from tests.test_cellsize import labyrinth, red_noise, ring_noise

PX, N = 0.25, 512


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_fine_ring_under_large_cells_is_found(seed: int) -> None:
    img = (
        labyrinth(N, PX, 20.0, seed)
        + 0.35 * labyrinth(N, PX, 4.0, seed + 10)
        + 0.3 * red_noise(N, PX, 2.5, seed)
    )
    r = cells.fine_ring(img, PX)
    assert r.found
    assert r.wavelength_m == pytest.approx(4.0, rel=0.12)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_large_cells_alone_give_no_fine_ring(seed: int) -> None:
    img = ring_noise(N, PX, 12.0, 0.12, seed) + 0.3 * red_noise(N, PX, 2.5, seed)
    r = cells.fine_ring(img, PX)
    assert not r.found


def test_red_noise_gives_no_fine_ring() -> None:
    assert not cells.fine_ring(red_noise(N, PX, 2.5, 5), PX).found


def test_fine_ring_checks_its_band() -> None:
    with pytest.raises(ValueError):
        cells.fine_ring(red_noise(N, PX, 2.5, 5), PX, lam_min=6.0, lam_max=3.0)


def test_a_sharp_labyrinths_harmonics_can_pass_for_a_fine_ring() -> None:
    """tanh-sharpened 12 m labyrinth: power at about a third of its wavelength, no finer pattern made."""
    hits = [
        cells.fine_ring(labyrinth(N, PX, 12.0, s) + 0.3 * red_noise(N, PX, 2.5, s), PX)
        for s in range(3)
    ]
    assert all(h.found for h in hits)
    assert all(3.5 < h.wavelength_m < 5.5 for h in hits)
