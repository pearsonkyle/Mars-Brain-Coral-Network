"""Tests for jp2_stream: a reduced codestream must decode to the same pixels."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jp2_stream as js

glymur = pytest.importorskip("glymur")
pytestmark = pytest.mark.filterwarnings("ignore:OpenJPEG library warning")


def _write(path: Path, data: np.ndarray, **kwargs: object) -> bytes:
    glymur.Jp2k(str(path), data=data, plt=True, **kwargs)
    return path.read_bytes()


def _file_fetcher(buf: bytes) -> js.Fetcher:
    def fetch(ranges: Sequence[js.ByteRange]) -> list[bytes]:
        return [buf[a:b] for a, b in ranges]

    return fetch


def _decode(path: Path, reduce: int) -> np.ndarray:
    step = 2**reduce
    return glymur.Jp2k(str(path))[::step, ::step]


@pytest.fixture
def image() -> np.ndarray:
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:600, 0:452]
    smooth = 400 + 300 * np.sin(x / 23.0) * np.cos(y / 17.0)
    return (smooth + rng.normal(0, 40, smooth.shape)).clip(0, 1023).astype(np.uint16)


@pytest.mark.parametrize("prog", ["PCRL", "RPCL", "CPRL", "LRCP", "RLCP"])
@pytest.mark.parametrize("reduce", [1, 2, 3])
def test_reduced_codestream_matches_full_decode(
    tmp_path: Path, image: np.ndarray, prog: str, reduce: int
) -> None:
    src = tmp_path / "src.jp2"
    buf = _write(src, image, prog=prog, numres=6, psizes=[(32, 32)], cbsize=(16, 16))
    layout = js.parse_header(buf)
    assert layout.progression == prog
    stream = js.build_reduced_codestream(layout, reduce, _file_fetcher(buf))
    out = tmp_path / "reduced.j2k"
    out.write_bytes(stream)
    expected = _decode(src, reduce)
    got = _decode(out, reduce)
    assert got.shape == expected.shape
    assert got.shape[::-1] == layout.reduced_size(reduce)
    np.testing.assert_array_equal(got, expected)


def test_layers_grid_offset_and_merged_ranges(
    tmp_path: Path, image: np.ndarray
) -> None:
    src = tmp_path / "src.j2k"
    buf = _write(
        src,
        image,
        prog="PCRL",
        numres=5,
        psizes=[(64, 64), (32, 32)],
        cbsize=(16, 16),
        cratios=(20, 5, 1),
        grid_offset=(13, 7),
    )
    layout = js.parse_header(buf)
    assert layout.layers == 3
    assert (layout.x0, layout.y0) == (7, 13)
    stream = js.build_reduced_codestream(layout, 2, _file_fetcher(buf), max_gap=512)
    out = tmp_path / "reduced.j2k"
    out.write_bytes(stream)
    np.testing.assert_array_equal(_decode(out, 2), _decode(src, 2))


def test_reduced_stream_is_much_smaller(tmp_path: Path, image: np.ndarray) -> None:
    src = tmp_path / "src.jp2"
    buf = _write(src, image, prog="PCRL", numres=6, psizes=[(32, 32)], cbsize=(16, 16))
    layout = js.parse_header(buf)
    packets = js.packet_order(layout)
    full = sum(p.length for p in packets)
    kept = sum(b - a for a, b in js.plan_ranges(packets, layout.levels - 2))
    assert kept < full / 4


def test_header_needs_more_data(tmp_path: Path, image: np.ndarray) -> None:
    buf = _write(
        tmp_path / "src.jp2", image, prog="PCRL", psizes=[(32, 32)], cbsize=(16, 16)
    )
    with pytest.raises(js.NeedMoreData):
        js.parse_header(buf[:120])


def test_missing_plt_is_rejected(tmp_path: Path, image: np.ndarray) -> None:
    path = tmp_path / "noplt.jp2"
    glymur.Jp2k(str(path), data=image, prog="PCRL")
    with pytest.raises(js.UnsupportedCodestream, match="PLT"):
        js.parse_header(path.read_bytes())


def test_multiple_tiles_rejected(tmp_path: Path, image: np.ndarray) -> None:
    buf = _write(tmp_path / "tiled.jp2", image, tilesize=(256, 256))
    with pytest.raises(js.UnsupportedCodestream):
        js.parse_header(buf)


def test_split_multipart_response() -> None:
    body = (
        b"--XYZ\r\nContent-Type: image/jp2\r\nContent-Range: bytes 0-3/100\r\n\r\n"
        b"abcd\r\n--XYZ\r\nContent-Type: image/jp2\r\nContent-Range: bytes 10-11/100\r\n\r\n"
        b"kl\r\n--XYZ--\r\n"
    )
    parts = js.split_range_response(
        206, "multipart/byteranges; boundary=XYZ", body, [(0, 4), (10, 12)]
    )
    assert parts == [b"abcd", b"kl"]


def test_split_full_response_and_single_range() -> None:
    data = bytes(range(50))
    assert js.split_range_response(200, "image/jp2", data, [(2, 4), (10, 13)]) == [
        b"\x02\x03",
        b"\n\x0b\x0c",
    ]
    assert js.split_range_response(206, "image/jp2", b"xyz", [(5, 8)]) == [b"xyz"]
    with pytest.raises(ValueError):
        js.split_range_response(206, "image/jp2", b"xyz", [(5, 8), (9, 10)])


# --- Regions at full resolution: only the precincts that reach a window are kept ---


@pytest.fixture
def big_image() -> np.ndarray:
    rng = np.random.default_rng(1)
    y, x = np.mgrid[0:900, 0:700]
    smooth = 500 + 250 * np.sin(x / 9.0) * np.cos(y / 13.0) + 0.2 * x
    return (smooth + rng.normal(0, 30, smooth.shape)).clip(0, 1023).astype(np.uint16)


@pytest.mark.parametrize("prog", ["PCRL", "RPCL", "LRCP"])
@pytest.mark.parametrize("irreversible", [False, True])
def test_region_codestream_matches_full_decode(
    tmp_path: Path, big_image: np.ndarray, prog: str, irreversible: bool
) -> None:
    src = tmp_path / "src.jp2"
    buf = _write(
        src,
        big_image,
        prog=prog,
        numres=6,
        psizes=[(32, 32)],
        cbsize=(16, 16),
        irreversible=irreversible,
    )
    layout = js.parse_header(buf)
    regions = [(100, 150, 228, 278), (600, 40, 700, 140), (850, 600, 900, 700)]
    stream = js.build_region_codestream(layout, regions, _file_fetcher(buf))
    out = tmp_path / "region.j2k"
    out.write_bytes(stream)
    # OpenJPEG's area decode of the original file is the reference: with the 9/7 filter it can
    # round a few pixels 1 DN away from a whole-image decode, and the region stream must match it.
    full = glymur.Jp2k(str(src))[:]
    original = glymur.Jp2k(str(src))
    jp = glymur.Jp2k(str(out))
    for r0, c0, r1, c1 in regions:
        got = jp[r0:r1, c0:c1]
        np.testing.assert_array_equal(got, original[r0:r1, c0:c1])
        assert np.abs(got.astype(int) - full[r0:r1, c0:c1]).max() <= (
            1 if irreversible else 0
        )


def test_region_with_offset_grid_and_reduce(
    tmp_path: Path, big_image: np.ndarray
) -> None:
    src = tmp_path / "src.j2k"
    buf = _write(
        src,
        big_image,
        prog="PCRL",
        numres=5,
        psizes=[(64, 64), (32, 32)],
        cbsize=(16, 16),
        cratios=(20, 5, 1),
        grid_offset=(13, 7),
        irreversible=True,
    )
    layout = js.parse_header(buf)
    region = (300, 200, 428, 328)
    stream = js.build_region_codestream(layout, [region], _file_fetcher(buf), reduce=1)
    out = tmp_path / "region.j2k"
    out.write_bytes(stream)
    expected = glymur.Jp2k(str(src))[300:428:2, 200:328:2]
    got = glymur.Jp2k(str(out))[300:428:2, 200:328:2]
    np.testing.assert_array_equal(got, expected)


def test_region_fetches_a_small_part(tmp_path: Path, big_image: np.ndarray) -> None:
    buf = _write(
        tmp_path / "src.jp2",
        big_image,
        prog="PCRL",
        numres=6,
        psizes=[(32, 32)],
        cbsize=(16, 16),
    )
    layout = js.parse_header(buf)
    packets = js.packet_order(layout)
    full = sum(p.length for p in packets)
    keep = js.region_packets(layout, packets, [(400, 300, 464, 364)])
    kept = sum(p.length for p, k in zip(packets, keep) if k)
    assert 0 < kept < full / 5


def test_region_outside_image_is_rejected(
    tmp_path: Path, big_image: np.ndarray
) -> None:
    buf = _write(
        tmp_path / "src.jp2", big_image, prog="PCRL", psizes=[(32, 32)], cbsize=(16, 16)
    )
    layout = js.parse_header(buf)
    with pytest.raises(ValueError, match="outside"):
        js.build_region_codestream(layout, [(880, 0, 1000, 10)], _file_fetcher(buf))
