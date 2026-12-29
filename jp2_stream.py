"""Stream only the low-resolution part of a JPEG 2000 image over HTTP.

HiRISE RDR images are single-tile JPEG 2000 files of up to a few GB, written
in PCRL order with 256x256 precincts and PLT markers (packet lengths). The
classifier only needs the image reduced by two wavelet levels (``rlevel=2``,
about 1 m/px), and those packets are less than a tenth of the file.

This module reads the codestream header, works out where every packet sits,
fetches only the packets of the resolutions needed (with HTTP range requests)
and writes a new, valid codestream in which every other packet is replaced by
an empty one. Decoding that codestream at the same reduction gives exactly
the same pixels as decoding the whole file.

``build_region_codestream`` does the same for windows at full resolution: it keeps only the
packets whose precincts reach the windows (with a margin for the wavelet filters), so a 256 m
window of a 1 GB image costs about 3 MB (``cellsize/survey.py`` uses it).

The browser app ports this module to TypeScript (``site/src/jp2``).

Example::

    python jp2_stream.py https://hirise-pds.lpl.arizona.edu/PDS/RDR/ESP/ORB_016200_016299/ESP_016287_2205/ESP_016287_2205_RED.JP2 out.j2k --reduce 2
"""

from __future__ import annotations

import argparse
import math
import struct
import time
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

# Marker codes (ITU-T T.800 Annex A)
SOC = 0xFF4F
SIZ = 0xFF51
COD = 0xFF52
COC = 0xFF53
TLM = 0xFF55
PLM = 0xFF57
PLT = 0xFF58
QCD = 0xFF5C
QCC = 0xFF5D
RGN = 0xFF5E
POC = 0xFF5F
PPM = 0xFF60
PPT = 0xFF61
CRG = 0xFF63
COM = 0xFF64
SOT = 0xFF90
SOD = 0xFF93
EOC = 0xFFD9

PROGRESSIONS = ("LRCP", "RLCP", "RPCL", "PCRL", "CPRL")

# One byte holding a single 0 bit is a valid header for an empty packet.
EMPTY_PACKET = b"\x00"

ByteRange = tuple[int, int]  # [start, end) in file offsets
Fetcher = Callable[[Sequence[ByteRange]], list[bytes]]


class NeedMoreData(Exception):
    """The header buffer ends before the first tile's data starts."""

    def __init__(self, needed: int) -> None:
        super().__init__(f"need at least {needed} bytes of header")
        self.needed = needed


class UnsupportedCodestream(ValueError):
    """The codestream uses a feature this streamer does not handle."""


@dataclass(frozen=True)
class Packet:
    """One packet of the tile, in codestream order."""

    component: int
    resolution: int
    precinct: int
    layer: int
    offset: int  # absolute file offset
    length: int


@dataclass
class CodestreamLayout:
    """What the header says about the codestream and where its packets are."""

    codestream_offset: int  # file offset of SOC
    width: int
    height: int
    x0: int
    y0: int
    components: int
    subsampling: list[tuple[int, int]]
    precision: list[int]
    signed: list[bool]
    progression: str
    layers: int
    levels: int
    precincts: list[tuple[int, int]]  # (PPx, PPy) per resolution, coarsest first
    main_header: bytes  # SIZ .. last main-header segment, TLM/PLM removed
    tile_data_offset: int  # file offset of the first byte after SOD
    packet_lengths: list[int] = field(default_factory=list)

    def reduced_size(self, reduce: int) -> tuple[int, int]:
        """Image size (width, height) after dropping ``reduce`` levels."""
        s = 1 << reduce
        return (
            math.ceil(self.width / s) - math.ceil(self.x0 / s),
            math.ceil(self.height / s) - math.ceil(self.y0 / s),
        )


def find_codestream(buf: bytes) -> int:
    """Return the offset of SOC in ``buf``, which is a JP2 file or a raw codestream."""
    if buf[:2] == b"\xff\x4f":
        return 0
    pos = 0
    while pos + 8 <= len(buf):
        length, box = struct.unpack(">I4s", buf[pos : pos + 8])
        header = 8
        if length == 1:
            if pos + 16 > len(buf):
                break
            length = struct.unpack(">Q", buf[pos + 8 : pos + 16])[0]
            header = 16
        if box == b"jp2c":
            return pos + header
        if length == 0:
            break
        pos += length
    raise NeedMoreData(pos + 4096) if pos + 8 > len(buf) else ValueError("no jp2c box")


def _decode_plt(segment: bytes) -> list[int]:
    lengths: list[int] = []
    value = 0
    for byte in segment[1:]:  # skip Zplt
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            lengths.append(value)
            value = 0
    if value:
        raise UnsupportedCodestream("PLT packet length continues into another marker")
    return lengths


def parse_header(buf: bytes) -> CodestreamLayout:
    """Parse the main header and first tile-part header.

    ``buf`` must start at the beginning of the file and reach past the SOD
    marker of the first tile; otherwise :class:`NeedMoreData` is raised.
    """
    cs = find_codestream(buf)
    if buf[cs : cs + 2] != b"\xff\x4f":
        raise ValueError("SOC marker not found")
    pos = cs + 2
    main: list[bytes] = []
    siz: tuple[int, ...] | None = None
    cod: bytes | None = None
    sot_seen = False
    plt_segments: list[tuple[int, list[int]]] = []
    tile_data = -1
    psot = 0
    sot_pos = 0
    while True:
        if pos + 4 > len(buf):
            raise NeedMoreData(max(len(buf) * 2, pos + 65536))
        marker, length = struct.unpack(">HH", buf[pos : pos + 4])
        if marker == SOD:
            tile_data = pos + 2
            break
        end = pos + 2 + length
        if end > len(buf):
            raise NeedMoreData(max(len(buf) * 2, end + 4096))
        seg = buf[pos + 4 : end]
        if marker == SIZ:
            siz = struct.unpack(">HIIIIIIIIH", seg[:36])
            ncomp = siz[9]
            comps = [seg[36 + 3 * i : 39 + 3 * i] for i in range(ncomp)]
        elif marker == COD:
            cod = seg
        elif marker in (COC, POC, PPM, PPT, RGN):
            name = {COC: "COC", POC: "POC", PPM: "PPM", PPT: "PPT", RGN: "RGN"}[marker]
            raise UnsupportedCodestream(f"{name} marker is not supported")
        elif marker == SOT:
            if sot_seen:
                raise UnsupportedCodestream("more than one tile-part header")
            sot_seen = True
            sot_pos = pos
            isot, psot, _tpsot, tnsot = struct.unpack(">HIBB", seg[:8])
            if isot != 0 or tnsot > 1:
                raise UnsupportedCodestream("only single tile, single tile-part images")
        elif marker == PLT:
            plt_segments.append((seg[0], _decode_plt(seg)))
        if not sot_seen and marker not in (TLM, PLM):
            main.append(buf[pos:end])
        pos = end

    if siz is None or cod is None:
        raise ValueError("SIZ or COD marker missing")
    _, xsiz, ysiz, xo, yo, xt, yt, xto, yto, ncomp = siz
    if xt < xsiz - xto or yt < ysiz - yto:
        raise UnsupportedCodestream("image has more than one tile")
    scod, prog = cod[0], cod[1]
    if scod & 0x06:
        raise UnsupportedCodestream("SOP/EPH markers are not supported")
    layers = struct.unpack(">H", cod[2:4])[0]
    levels = cod[5]
    if scod & 0x01:
        precincts = [(b & 0x0F, b >> 4) for b in cod[10 : 10 + levels + 1]]
    else:
        precincts = [(15, 15)] * (levels + 1)
    if not plt_segments:
        raise UnsupportedCodestream("no PLT markers: packet offsets are unknown")
    plt_segments.sort(key=lambda s: s[0])
    lengths = [n for _, seg_lengths in plt_segments for n in seg_lengths]
    if psot and tile_data - sot_pos + sum(lengths) != psot:
        raise UnsupportedCodestream("PLT lengths do not add up to the tile length")

    return CodestreamLayout(
        codestream_offset=cs,
        width=xsiz,
        height=ysiz,
        x0=xo,
        y0=yo,
        components=ncomp,
        subsampling=[(c[1], c[2]) for c in comps],
        precision=[(c[0] & 0x7F) + 1 for c in comps],
        signed=[bool(c[0] & 0x80) for c in comps],
        progression=PROGRESSIONS[prog],
        layers=layers,
        levels=levels,
        precincts=precincts,
        main_header=b"".join(main),
        tile_data_offset=tile_data,
        packet_lengths=lengths,
    )


@dataclass(frozen=True)
class _Res:
    trx0: int
    try0: int
    trx1: int
    try1: int
    ppx: int
    ppy: int
    pw: int
    ph: int


def _resolutions(layout: CodestreamLayout, comp: int) -> list[_Res]:
    dxr, dyr = layout.subsampling[comp]
    tcx0, tcy0 = math.ceil(layout.x0 / dxr), math.ceil(layout.y0 / dyr)
    tcx1, tcy1 = math.ceil(layout.width / dxr), math.ceil(layout.height / dyr)
    out = []
    for r in range(layout.levels + 1):
        s = 1 << (layout.levels - r)
        trx0, try0 = math.ceil(tcx0 / s), math.ceil(tcy0 / s)
        trx1, try1 = math.ceil(tcx1 / s), math.ceil(tcy1 / s)
        ppx, ppy = layout.precincts[r]
        pw = (math.ceil(trx1 / (1 << ppx)) - trx0 // (1 << ppx)) if trx1 > trx0 else 0
        ph = (math.ceil(try1 / (1 << ppy)) - try0 // (1 << ppy)) if try1 > try0 else 0
        out.append(_Res(trx0, try0, trx1, try1, ppx, ppy, pw, ph))
    return out


def _position_packets(layout: CodestreamLayout, order: str) -> Iterator[tuple[int, int, int, int]]:
    """Yield (component, resolution, precinct, layer) for RPCL, PCRL and CPRL.

    Follows T.800 B.12.1.3-5, the same walk OpenJPEG's packet iterator does.
    """
    nl = layout.levels
    res = [_resolutions(layout, c) for c in range(layout.components)]
    dx = min(
        layout.subsampling[c][0] << (res[c][r].ppx + nl - r) for c in range(layout.components) for r in range(nl + 1)
    )
    dy = min(
        layout.subsampling[c][1] << (res[c][r].ppy + nl - r) for c in range(layout.components) for r in range(nl + 1)
    )
    x0, y0, x1, y1 = layout.x0, layout.y0, layout.width, layout.height

    def steps(start: int, stop: int, step: int) -> Iterator[int]:
        v = start
        while v < stop:
            yield v
            v += step - (v % step)

    def precinct_at(c: int, r: int, x: int, y: int) -> int | None:
        rr = res[c][r]
        if rr.pw == 0 or rr.ph == 0:
            return None
        level = nl - r
        dxr, dyr = layout.subsampling[c]
        rpx, rpy = rr.ppx + level, rr.ppy + level
        if not (y % (dyr << rpy) == 0 or (y == y0 and ((rr.try0 << level) % (1 << rpy)))):
            return None
        if not (x % (dxr << rpx) == 0 or (x == x0 and ((rr.trx0 << level) % (1 << rpx)))):
            return None
        prci = math.ceil(x / (dxr << level)) // (1 << rr.ppx) - rr.trx0 // (1 << rr.ppx)
        prcj = math.ceil(y / (dyr << level)) // (1 << rr.ppy) - rr.try0 // (1 << rr.ppy)
        return prci + prcj * rr.pw

    def emit(c: int, r: int, x: int, y: int) -> Iterator[tuple[int, int, int, int]]:
        p = precinct_at(c, r, x, y)
        if p is not None:
            for layer in range(layout.layers):
                yield c, r, p, layer

    if order == "RPCL":
        for r in range(nl + 1):
            for y in steps(y0, y1, dy):
                for x in steps(x0, x1, dx):
                    for c in range(layout.components):
                        yield from emit(c, r, x, y)
    elif order == "PCRL":
        for y in steps(y0, y1, dy):
            for x in steps(x0, x1, dx):
                for c in range(layout.components):
                    for r in range(nl + 1):
                        yield from emit(c, r, x, y)
    elif order == "CPRL":
        for c in range(layout.components):
            for y in steps(y0, y1, dy):
                for x in steps(x0, x1, dx):
                    for r in range(nl + 1):
                        yield from emit(c, r, x, y)
    else:
        raise ValueError(order)


def packet_order(layout: CodestreamLayout) -> list[Packet]:
    """Every packet of the tile in codestream order, with its file offset."""
    nl = layout.levels
    order = layout.progression
    keys: Iterator[tuple[int, int, int, int]]
    if order in ("LRCP", "RLCP"):
        res = [_resolutions(layout, c) for c in range(layout.components)]

        def raster() -> Iterator[tuple[int, int, int, int]]:
            outer = range(layout.layers) if order == "LRCP" else range(nl + 1)
            inner = range(nl + 1) if order == "LRCP" else range(layout.layers)
            for a in outer:
                for b in inner:
                    layer, r = (a, b) if order == "LRCP" else (b, a)
                    for c in range(layout.components):
                        for p in range(res[c][r].pw * res[c][r].ph):
                            yield c, r, p, layer

        keys = raster()
    else:
        keys = _position_packets(layout, order)
    packets: list[Packet] = []
    offset = layout.tile_data_offset
    lengths = layout.packet_lengths
    for i, (c, r, p, layer) in enumerate(keys):
        if i >= len(lengths):
            raise UnsupportedCodestream("more packets than PLT lengths")
        packets.append(Packet(c, r, p, layer, offset, lengths[i]))
        offset += lengths[i]
    if len(packets) != len(lengths):
        raise UnsupportedCodestream(f"{len(packets)} packets expected, PLT lists {len(lengths)}")
    return packets


def plan_ranges(packets: Sequence[Packet], max_resolution: int, max_gap: int = 0) -> list[ByteRange]:
    """Byte ranges covering every packet at or below ``max_resolution``.

    Neighbouring ranges closer than ``max_gap`` bytes are merged, which trades
    a little extra download for fewer ranges.
    """
    ranges: list[ByteRange] = []
    for p in packets:
        if p.resolution > max_resolution or p.length == 0:
            continue
        if ranges and p.offset - ranges[-1][1] <= max_gap:
            ranges[-1] = (ranges[-1][0], p.offset + p.length)
        else:
            ranges.append((p.offset, p.offset + p.length))
    return ranges


def build_reduced_codestream(layout: CodestreamLayout, reduce: int, fetch: Fetcher, max_gap: int = 0) -> bytes:
    """Fetch the packets needed to decode at ``reduce`` and return a J2K codestream.

    ``fetch`` receives a list of [start, end) file ranges and returns their
    bytes in the same order. Decode the result with ``reduce`` (glymur's
    ``rlevel``, OpenJPEG's ``-r``); a larger reduction also works.
    """
    if not 0 <= reduce <= layout.levels:
        raise ValueError(f"reduce must be between 0 and {layout.levels}")
    packets = packet_order(layout)
    keep = layout.levels - reduce
    return _assemble(layout, packets, [p.resolution <= keep for p in packets], fetch, max_gap)


Region = tuple[int, int, int, int]  # (row0, col0, row1, col1) in image pixels, end exclusive

# Coefficients of padding, at each resolution, around a region. The 9/7 synthesis filters reach
# 4 samples either side per level; 8 leaves room for the boundary extension of a precinct edge.
REGION_MARGIN = 8


def precinct_bounds(layout: CodestreamLayout, packet: Packet) -> Region:
    """The part of the image (rows and columns, end exclusive) a packet's precinct covers."""
    rr = _resolutions(layout, packet.component)[packet.resolution]
    dxr, dyr = layout.subsampling[packet.component]
    scale = 1 << (layout.levels - packet.resolution)
    prci, prcj = packet.precinct % rr.pw, packet.precinct // rr.pw
    px0 = ((rr.trx0 >> rr.ppx) + prci) << rr.ppx
    py0 = ((rr.try0 >> rr.ppy) + prcj) << rr.ppy
    x0, x1 = max(px0, rr.trx0), min(px0 + (1 << rr.ppx), rr.trx1)
    y0, y1 = max(py0, rr.try0), min(py0 + (1 << rr.ppy), rr.try1)
    return (
        y0 * scale * dyr - layout.y0,
        x0 * scale * dxr - layout.x0,
        y1 * scale * dyr - layout.y0,
        x1 * scale * dxr - layout.x0,
    )


def region_packets(
    layout: CodestreamLayout,
    packets: Sequence[Packet],
    regions: Sequence[Region],
    reduce: int = 0,
    margin: int = REGION_MARGIN,
) -> list[bool]:
    """Which packets a decoder needs to rebuild ``regions`` exactly at ``reduce``.

    A packet is kept when its resolution is decoded and its precinct, grown by
    ``margin`` coefficients of that resolution, overlaps a region.
    """
    keep_res = layout.levels - reduce
    out = []
    for p in packets:
        if p.resolution > keep_res:
            out.append(False)
            continue
        pad = margin << (layout.levels - p.resolution)
        b0, b1, b2, b3 = precinct_bounds(layout, p)
        out.append(
            any(b0 - pad < r1 and r0 < b2 + pad and b1 - pad < c1 and c0 < b3 + pad for r0, c0, r1, c1 in regions)
        )
    return out


def build_region_codestream(
    layout: CodestreamLayout,
    regions: Sequence[Region],
    fetch: Fetcher,
    reduce: int = 0,
    max_gap: int = 0,
    margin: int = REGION_MARGIN,
) -> bytes:
    """Fetch only the packets needed to decode ``regions`` and return a J2K codestream.

    Regions are (row0, col0, row1, col1) in full-resolution image pixels. Every
    other packet is written empty, so the codestream keeps the image's size;
    decode it with an area (glymur's ``read(area=...)``, OpenJPEG's ``-d``) inside
    a region, at ``reduce`` or coarser, and the pixels equal the whole file's.
    """
    if not 0 <= reduce <= layout.levels:
        raise ValueError(f"reduce must be between 0 and {layout.levels}")
    w, h = layout.width - layout.x0, layout.height - layout.y0
    for r0, c0, r1, c1 in regions:
        if not (0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w):
            raise ValueError(f"region {(r0, c0, r1, c1)} is outside the {h}x{w} image")
    packets = packet_order(layout)
    return _assemble(layout, packets, region_packets(layout, packets, regions, reduce, margin), fetch, max_gap)


def _assemble(
    layout: CodestreamLayout, packets: Sequence[Packet], keep: Sequence[bool], fetch: Fetcher, max_gap: int
) -> bytes:
    """Fetch the kept packets and write a single-tile codestream with the rest empty."""
    ranges: list[ByteRange] = []
    for p, k in zip(packets, keep):
        if not k or p.length == 0:
            continue
        if ranges and p.offset - ranges[-1][1] <= max_gap:
            ranges[-1] = (ranges[-1][0], p.offset + p.length)
        else:
            ranges.append((p.offset, p.offset + p.length))
    chunks = fetch(ranges)
    if len(chunks) != len(ranges):
        raise ValueError("fetch returned the wrong number of ranges")
    for (start, end), chunk in zip(ranges, chunks):
        if len(chunk) != end - start:
            raise ValueError(f"range {start}-{end} returned {len(chunk)} bytes")

    body = bytearray()
    ri = 0
    for p, k in zip(packets, keep):
        if not k or p.length == 0:
            body += EMPTY_PACKET if p.length else b""
            continue
        while ranges[ri][1] <= p.offset:
            ri += 1
        start = p.offset - ranges[ri][0]
        body += chunks[ri][start : start + p.length]

    tile_header = struct.pack(">HHHIBB", SOT, 10, 0, 0, 0, 1)
    psot = len(tile_header) + 2 + len(body)
    tile_header = struct.pack(">HHHIBB", SOT, 10, 0, psot, 0, 1)
    return b"".join(
        [
            struct.pack(">H", SOC),
            layout.main_header,
            tile_header,
            struct.pack(">H", SOD),
            bytes(body),
            struct.pack(">H", EOC),
        ]
    )


def http_fetcher(url: str, ranges_per_request: int = 200, timeout: float = 120) -> Fetcher:
    """A fetcher that asks for many ranges per request (multipart/byteranges)."""

    def fetch(ranges: Sequence[ByteRange]) -> list[bytes]:
        out: list[bytes] = []
        for i in range(0, len(ranges), ranges_per_request):
            group = ranges[i : i + ranges_per_request]
            spec = ",".join(f"{a}-{b - 1}" for a, b in group)
            req = urllib.request.Request(url, headers={"Range": f"bytes={spec}"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                ctype = resp.headers.get("Content-Type", "")
                data = resp.read()
                status = resp.status
            out.extend(split_range_response(status, ctype, data, group))
        return out

    return fetch


def split_range_response(status: int, content_type: str, data: bytes, ranges: Sequence[ByteRange]) -> list[bytes]:
    """Split a range response into one bytes object per requested range."""
    if status == 200:
        return [data[a:b] for a, b in ranges]
    if status != 206:
        raise ValueError(f"unexpected HTTP status {status}")
    if "multipart/byteranges" not in content_type:
        if len(ranges) != 1:
            raise ValueError("server answered a multi-range request with one range")
        return [data]
    boundary = content_type.split("boundary=")[1].strip().strip('"').encode()
    parts: dict[int, bytes] = {}
    pos = 0
    delim = b"--" + boundary
    while True:
        pos = data.find(delim, pos)
        if pos < 0 or data[pos + len(delim) : pos + len(delim) + 2] == b"--":
            break
        head_end = data.find(b"\r\n\r\n", pos)
        head = data[pos:head_end].decode("latin-1")
        crange = next(line for line in head.split("\r\n") if line.lower().startswith("content-range:"))
        span = crange.split("bytes", 1)[1].strip().split("/")[0]
        start, end = (int(v) for v in span.split("-"))
        body_start = head_end + 4
        parts[start] = data[body_start : body_start + end - start + 1]
        pos = body_start + end - start + 1
    out = []
    for a, b in ranges:
        if a not in parts:
            raise ValueError(f"range {a}-{b} missing from multipart response")
        out.append(parts[a][: b - a])
    return out


def read_header(url: str, start_bytes: int = 262144) -> CodestreamLayout:
    """Fetch just enough of ``url`` to parse its header."""
    size = start_bytes
    while True:
        req = urllib.request.Request(url, headers={"Range": f"bytes=0-{size - 1}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            buf = resp.read()
        try:
            return parse_header(buf)
        except NeedMoreData as e:
            if len(buf) < size:
                raise
            size = max(e.needed, size * 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("url", help="URL of a JPEG 2000 file (HTTP server must allow ranges)")
    parser.add_argument("output", help="path for the reduced .j2k codestream")
    parser.add_argument("-r", "--reduce", type=int, default=2, help="levels to drop")
    parser.add_argument("--max-gap", type=int, default=16384, help="merge ranges this close")
    args = parser.parse_args()

    t0 = time.time()
    layout = read_header(args.url)
    packets = packet_order(layout)
    ranges = plan_ranges(packets, layout.levels - args.reduce, args.max_gap)
    total = sum(b - a for a, b in ranges)
    print(f"{layout.width}x{layout.height} {layout.progression}, {len(packets)} packets")
    print(f"fetching {total / 1e6:.1f} MB in {len(ranges)} ranges")
    stream = build_reduced_codestream(layout, args.reduce, http_fetcher(args.url), args.max_gap)
    with open(args.output, "wb") as f:
        f.write(stream)
    w, h = layout.reduced_size(args.reduce)
    print(f"wrote {len(stream) / 1e6:.1f} MB ({w}x{h} at reduce={args.reduce}) in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
