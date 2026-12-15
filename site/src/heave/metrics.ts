/** Measurements of a sorted pattern, written to be comparable with a rock survey. */
import { boxMean, type HeaveState } from "./model";

export type PatternClass = "unsorted" | "islands" | "labyrinth" | "circles" | "stripes" | "polygons";

export interface PatternMetrics {
  /** Number of cells measured. */
  cells: number;
  /** Share of the ground that is stone domain. */
  stoneArea: number;
  /** Share of all stones that sit in stone domains. */
  sorted: number;
  /** Separate stone domains and separate soil domains. */
  stoneDomains: number;
  soilDomains: number;
  /** +1: stone islands in soil. -1: soil islands in stone. */
  connectivity: number;
  /** 0 (no preferred direction) to 1 (parallel stripes). */
  anisotropy: number;
  /** Direction of the stone domains' long axis, degrees from +x. */
  axisDeg: number;
  /** Mean distance between stone domains along straight transects, cells. */
  spacing: number;
  /** Stones seen from above (top of each stack), as a share of the cells. */
  visible: number;
  pattern: PatternClass;
}

/** Cells whose stack is at least half the deepest allowed. */
export function stoneMask(count: ArrayLike<number>, hMax: number): Uint8Array {
  const m = new Uint8Array(count.length);
  const t = Math.max(1, hMax / 2);
  for (let k = 0; k < m.length; k++) m[k] = count[k] >= t ? 1 : 0;
  return m;
}

/** Connected groups of cells equal to `value` on a periodic grid. */
export function countDomains(mask: Uint8Array, nx: number, ny: number, value: number, minCells = 4): number {
  const seen = new Uint8Array(mask.length);
  const stack: number[] = [];
  let n = 0;
  for (let start = 0; start < mask.length; start++) {
    if (seen[start] || mask[start] !== value) continue;
    let size = 0;
    stack.push(start);
    seen[start] = 1;
    while (stack.length) {
      const c = stack.pop() as number;
      size++;
      const i = c % nx;
      const j = (c - i) / nx;
      const nb = [j * nx + ((i + 1) % nx), j * nx + ((i - 1 + nx) % nx), ((j + 1) % ny) * nx + i, ((j - 1 + ny) % ny) * nx + i];
      for (const q of nb) {
        if (!seen[q] && mask[q] === value) {
          seen[q] = 1;
          stack.push(q);
        }
      }
    }
    if (size >= minCells) n++;
  }
  return n;
}

/** Mean distance between stone domains: twice the transect length over the number of edges crossed. */
export function transectSpacing(mask: Uint8Array, nx: number, ny: number): number {
  let edges = 0;
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const c = j * nx + i;
      if (mask[c] !== mask[j * nx + ((i + 1) % nx)]) edges++;
      if (mask[c] !== mask[((j + 1) % ny) * nx + i]) edges++;
    }
  }
  return edges === 0 ? Infinity : (2 * 2 * nx * ny) / edges;
}

/** Orientation of the pattern from the gradients of the smoothed stone depth. */
export function orientation(count: ArrayLike<number>, nx: number, ny: number): { anisotropy: number; axisDeg: number } {
  const tmp = new Float32Array(nx * ny);
  const f = boxMean(count, nx, ny, 1, tmp, new Float32Array(nx * ny));
  let a = 0;
  let b = 0;
  let c = 0;
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const gx = f[j * nx + ((i + 1) % nx)] - f[j * nx + ((i - 1 + nx) % nx)];
      const gy = f[((j + 1) % ny) * nx + i] - f[((j - 1 + ny) % ny) * nx + i];
      a += gx * gx;
      b += gx * gy;
      c += gy * gy;
    }
  }
  const tr = a + c;
  if (tr === 0) return { anisotropy: 0, axisDeg: 0 };
  const anisotropy = Math.hypot(a - c, 2 * b) / tr;
  const theta = 0.5 * Math.atan2(2 * b, a - c) + Math.PI / 2;
  let deg = (theta * 180) / Math.PI;
  if (deg >= 180) deg -= 180;
  if (deg < 0) deg += 180;
  return { anisotropy, axisDeg: deg };
}

/** Mean domain area over spacing squared above which domains count as elongated. */
export const ELONGATED = 0.4;

export function classify(m: Omit<PatternMetrics, "pattern">): PatternClass {
  if (m.sorted < 0.5 || m.stoneDomains + m.soilDomains === 0) return "unsorted";
  if (m.anisotropy > 0.35) return "stripes";
  // Compact domains are islands or circles; domains longer than the spacing make a labyrinth or a net.
  const cells = m.cells;
  const stoneSize = (m.stoneArea * cells) / Math.max(1, m.stoneDomains) / (m.spacing * m.spacing);
  const soilSize = ((1 - m.stoneArea) * cells) / Math.max(1, m.soilDomains) / (m.spacing * m.spacing);
  // A net of narrow stone domains that closes around several soil cells.
  if (m.stoneArea < 0.45 && m.soilDomains >= 3 && stoneSize > ELONGATED) return "polygons";
  if (m.connectivity > 0.5) return stoneSize > ELONGATED ? "labyrinth" : "islands";
  if (m.connectivity < -0.5) return soilSize > ELONGATED ? "labyrinth" : "circles";
  return "labyrinth";
}

export function measure(state: HeaveState): PatternMetrics {
  const { nx, ny, hMax } = state.params;
  const mask = stoneMask(state.count, hMax);
  let area = 0;
  let inDomain = 0;
  let total = 0;
  let visible = 0;
  for (let k = 0; k < mask.length; k++) {
    area += mask[k];
    total += state.count[k];
    if (mask[k]) inDomain += state.count[k];
    if (state.count[k] > 0) visible++;
  }
  const stoneDomains = countDomains(mask, nx, ny, 1);
  const soilDomains = countDomains(mask, nx, ny, 0);
  const both = stoneDomains + soilDomains;
  const base = {
    cells: mask.length,
    stoneArea: area / mask.length,
    sorted: total ? inDomain / total : 0,
    stoneDomains,
    soilDomains,
    connectivity: both ? (stoneDomains - soilDomains) / both : 0,
    ...orientation(state.count, nx, ny),
    spacing: transectSpacing(mask, nx, ny),
    visible: visible / mask.length,
  };
  return { ...base, pattern: classify(base) };
}

/**
 * Stone density on the highest ground divided by that on the lowest, the
 * survey's "ridge ÷ trough". Relief is taken as the stack depth smoothed over
 * `smooth` cells (stone domains stand above soil domains); `tail` is the share
 * of the terrain counted as ridge and as trough.
 */
export function ridgeTroughRatio(count: ArrayLike<number>, nx: number, ny: number, smooth: number, tail = 0.05): number {
  const tmp = new Float32Array(nx * ny);
  const z = boxMean(count, nx, ny, Math.max(1, Math.round(smooth)), tmp, new Float32Array(nx * ny));
  const order = Array.from(z.keys()).sort((p, q) => z[p] - z[q]);
  const n = Math.max(1, Math.round(tail * order.length));
  let low = 0;
  let high = 0;
  for (let k = 0; k < n; k++) {
    low += count[order[k]];
    high += count[order[order.length - 1 - k]];
  }
  return low === 0 ? Infinity : high / low;
}
