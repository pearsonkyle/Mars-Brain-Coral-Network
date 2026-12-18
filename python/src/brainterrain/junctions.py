"""How the ridges or troughs of a pattern meet: Y and T junctions (cracks) or loose ends (a labyrinth).

Thermal contraction cracks join: young cracks end against older ones at right angles (T), mature nets
re-crack into three-way junctions near 120° (Y). A labyrinth from sorting or buckling has no junction rule:
its lines end and bend more often than they meet. This module takes a height grid, keeps the scales of
the pattern (a band from the wavelength down to a quarter of it), marks the troughs (or ridges), thins
them to one-pixel lines, prunes spurs shorter than a quarter wavelength, and measures every junction's
arms by the direction of their outer half, a quarter wavelength out.

numpy only: no plotting, no I/O.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .cells import _check, _detrend

# Gap between neighbouring arms (degrees) above which a three-way junction is a T.
T_GAP_DEG = 160.0
# Smallest gap a Y may have; a narrower one is a split line rather than a junction rule.
Y_MIN_GAP_DEG = 70.0

_OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


@dataclass(frozen=True)
class JunctionStats:
    junctions: (
        int  # meeting points with three or more arms of at least half an arm length
    )
    three_way: int
    y_like: int  # three arms, no gap above T_GAP_DEG, none below Y_MIN_GAP_DEG
    t_like: int  # three arms, one gap of T_GAP_DEG or more
    ends: int  # free ends of the pruned lines, away from the border
    area_px: int  # area searched (border margin left out)

    @property
    def y_share(self) -> float:
        return self.y_like / self.three_way if self.three_way else float("nan")

    @property
    def t_share(self) -> float:
        return self.t_like / self.three_way if self.three_way else float("nan")

    @property
    def ends_per_junction(self) -> float:
        return self.ends / self.junctions if self.junctions else float("inf")


@dataclass(frozen=True)
class NetworkResult(JunctionStats):
    wavelength_m: float = float("nan")
    pixel_m: float = float("nan")

    @property
    def junctions_per_cell(self) -> float:
        """Junctions per wavelength squared (a Voronoi net has two vertices per cell)."""
        cells = self.area_px * self.pixel_m**2 / self.wavelength_m**2
        return self.junctions / cells if cells else float("nan")


def _neighbours(m: np.ndarray) -> list[np.ndarray]:
    p = np.pad(m, 1)
    h, w = m.shape
    # P2..P9 clockwise from north, as in Zhang & Suen (1984).
    order = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    return [p[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] for dy, dx in order]


def thin(mask: np.ndarray) -> np.ndarray:
    """Zhang–Suen thinning (1984): one-pixel, 8-connected centre lines of a binary mask."""
    m = np.asarray(mask, dtype=bool).copy()
    while True:
        changed = False
        for step in (0, 1):
            n = [v.astype(np.int8) for v in _neighbours(m)]
            b = sum(n)
            seq = n + [n[0]]
            a = sum(
                ((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.int8) for i in range(8)
            )
            p2, p4, p6, p8 = n[0], n[2], n[4], n[6]
            if step == 0:
                c = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                c = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            rm = m & (b >= 2) & (b <= 6) & (a == 1) & c
            if rm.any():
                m[rm] = False
                changed = True
        if not changed:
            return m


def _degree(sk: np.ndarray) -> np.ndarray:
    return sum(v.astype(np.int8) for v in _neighbours(sk)) * sk


def _crossings(sk: np.ndarray) -> np.ndarray:
    """Number of separate line pieces around each skeleton pixel (0 to 1 transitions round its 8 neighbours).

    1 is an end, 2 a point on a line, 3 or more a junction; unlike the neighbour count it does not mistake a
    staircase step of a diagonal line for a junction.
    """
    n = [v.astype(np.int8) for v in _neighbours(sk)]
    seq = n + [n[0]]
    return (
        sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.int8) for i in range(8)) * sk
    )


def prune(sk: np.ndarray, length: int) -> np.ndarray:
    """Take free ends back by ``length`` pixels: spurs shorter than that vanish, long lines lose their tips."""
    s = sk.copy()
    for _ in range(length):
        d = _degree(s)
        ends = ((_crossings(s) == 1) & (d <= 2)) | ((d == 0) & s)
        if not ends.any():
            break
        s[ends] = False
    return s


def _clusters(
    points: np.ndarray, shape: tuple[int, int]
) -> list[list[tuple[int, int]]]:
    """Group junction pixels that touch (8-connected, within 2 pixels)."""
    on = np.zeros(shape, bool)
    on[points[:, 0], points[:, 1]] = True
    seen = np.zeros(shape, bool)
    out = []
    for y0, x0 in points:
        if seen[y0, x0]:
            continue
        q, grp = deque([(y0, x0)]), []
        seen[y0, x0] = True
        while q:
            y, x = q.popleft()
            grp.append((y, x))
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    v, u = y + dy, x + dx
                    if (
                        0 <= v < shape[0]
                        and 0 <= u < shape[1]
                        and on[v, u]
                        and not seen[v, u]
                    ):
                        seen[v, u] = True
                        q.append((v, u))
        out.append(grp)
    return out


def junction_stats(
    sk: np.ndarray, arm_px: int, margin: int | None = None
) -> JunctionStats:
    """Junctions of a one-pixel skeleton: arms walked ``arm_px`` out; centres within ``margin`` of the border left out."""
    sk = np.asarray(sk, dtype=bool)
    h, w = sk.shape
    margin = arm_px if margin is None else margin
    deg = _degree(sk)
    jpts = np.argwhere(_crossings(sk) >= 3)
    groups = _clusters(jpts, sk.shape) if len(jpts) else []
    in_j = np.zeros_like(sk)
    for g in groups:
        for y, x in g:
            in_j[y, x] = True
    n_j = n3 = ny = nt = 0
    for g in groups:
        cy = float(np.mean([p[0] for p in g]))
        cx = float(np.mean([p[1] for p in g]))
        if not (margin <= cy < h - margin and margin <= cx < w - margin):
            continue
        gset = set(g)
        starts = {
            (y + dy, x + dx)
            for y, x in g
            for dy, dx in _OFFS
            if 0 <= y + dy < h
            and 0 <= x + dx < w
            and sk[y + dy, x + dx]
            and (y + dy, x + dx) not in gset
        }
        dirs = []
        taken: set[tuple[int, int]] = set()  # pixels already on an arm of this junction
        for s in sorted(starts):
            if s in taken:
                continue
            path = [s]
            seen = set(gset) | starts
            while len(path) < arm_px:
                y, x = path[-1]
                nxt = [
                    (y + dy, x + dx)
                    for dy, dx in _OFFS
                    if 0 <= y + dy < h
                    and 0 <= x + dx < w
                    and sk[y + dy, x + dx]
                    and (y + dy, x + dx) not in seen
                ]
                if not nxt or (in_j[path[-1]] and len(path) > 1):
                    break
                p = min(nxt, key=lambda q: abs(q[0] - y) + abs(q[1] - x))
                seen.update(nxt)
                path.append(p)
            # Two start pixels on the same line (one beside, one diagonal) give one arm, not two.
            if len(path) > 1 and path[1] in taken:
                continue
            taken.update(path)
            if len(path) >= arm_px / 2:
                # Direction of the arm's outer half: the junction's own rounding (a trough's width) left out.
                (ey, ex), (my, mx) = path[-1], path[len(path) // 2]
                dirs.append(math.degrees(math.atan2(-(ey - my), ex - mx)) % 360)
        if len(dirs) < 3:
            continue
        n_j += 1
        if len(dirs) == 3:
            n3 += 1
            a = sorted(dirs)
            gaps = [a[1] - a[0], a[2] - a[1], 360 - a[2] + a[0]]
            if max(gaps) >= T_GAP_DEG:
                nt += 1
            elif min(gaps) >= Y_MIN_GAP_DEG:
                ny += 1
    ends = np.argwhere((_crossings(sk) == 1) & (deg <= 2))
    inner = (
        (ends[:, 0] >= margin)
        & (ends[:, 0] < h - margin)
        & (ends[:, 1] >= margin)
        & (ends[:, 1] < w - margin)
    )
    area = max(h - 2 * margin, 0) * max(w - 2 * margin, 0)
    return JunctionStats(n_j, n3, ny, nt, int(inner.sum()), area)


def pattern_band(z: np.ndarray, pixel_m: float, wavelength_m: float) -> np.ndarray:
    """Heights with the plane, the scales above twice the wavelength and below a quarter of it taken out."""
    a = _detrend(_check(z, pixel_m))
    n = a.shape[0]
    k = np.fft.fftfreq(n, pixel_m)
    kr = np.hypot(*np.meshgrid(k, k, indexing="ij"))
    lo, hi = 1 / (2 * wavelength_m), 4 / wavelength_m
    gain = np.clip((kr - lo / 2) / (lo / 2), 0, 1) * np.clip(
        (hi * 1.5 - kr) / (hi / 2), 0, 1
    )
    return np.fft.ifft2(np.fft.fft2(a) * gain).real


def network(
    z: np.ndarray, pixel_m: float, wavelength_m: float, which: str = "trough"
) -> NetworkResult:
    """Junction statistics of the troughs (heights below the band's mean) or ridges of a square height grid."""
    if which not in ("trough", "ridge"):
        raise ValueError(f"which must be 'trough' or 'ridge', got {which!r}")
    a = _check(z, pixel_m)
    n = a.shape[0]
    if not (
        math.isfinite(wavelength_m) and 6 * pixel_m <= wavelength_m <= n * pixel_m / 4
    ):
        raise ValueError(
            f"wavelength {wavelength_m!r} m must lie between 6 pixels and a quarter of the patch"
        )
    b = pattern_band(a, pixel_m, wavelength_m)
    mask = b < 0 if which == "trough" else b > 0
    arm = max(4, round(wavelength_m / 4 / pixel_m))
    sk = prune(thin(mask), arm // 2)
    st = junction_stats(sk, arm, margin=arm)
    return NetworkResult(**st.__dict__, wavelength_m=wavelength_m, pixel_m=pixel_m)
