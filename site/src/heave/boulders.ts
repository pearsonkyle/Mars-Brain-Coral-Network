/**
 * Boulders, one by one, carried by the sorting model.
 *
 * `model.ts` sorts clasts one cell wide. The rocks a HiRISE survey counts are
 * larger than that, so each is tracked here as a disc with its own diameter:
 *
 *  - it feels the same three rules as a small stone, with the sorting gradient
 *    and the uplift averaged over its footprint (a rock wider than the pattern
 *    feels almost nothing);
 *  - it moves by its mobility, the share of its height inside the layer that
 *    freezes and thaws, min(1, layer / diameter): frost cannot grip what is
 *    rooted below it;
 *  - discs do not overlap: after each cycle overlapping pairs are pushed apart
 *    along the line between their centres, the smaller rock moving more
 *    (overdamped contacts; no inertia, as nothing here moves fast).
 *
 * The coupling is one way: boulders follow the fines and do not push them.
 */
import type { HeaveState } from "./model";

export interface Boulders {
  x: Float32Array;
  y: Float32Array;
  /** Diameter, cells. */
  d: Float32Array;
  /** Mobility, 0 to 1. */
  mobility: Float32Array;
}

/** Share of a rock of diameter `d` that the freezing layer holds. */
export function mobilityOf(d: number, layer: number): number {
  if (!(d > 0) || !(layer > 0)) throw new RangeError(`diameter and layer must be positive, got ${d} and ${layer}`);
  return Math.min(1, layer / d);
}

/**
 * Diameters from the survey's size distribution: the number of rocks larger
 * than D falls as exp(-D / d0) above the smallest rock counted.
 */
export function sampleDiameter(u: number, dMin: number, d0: number, dMax: number): number {
  if (!(u >= 0 && u < 1)) throw new RangeError(`u must be in [0, 1), got ${u}`);
  return Math.min(dMax, dMin - d0 * Math.log(1 - u));
}

export interface BoulderSetup {
  count: number;
  /** Smallest diameter, e-folding diameter and largest diameter, cells. */
  dMin: number;
  d0: number;
  dMax: number;
  /** Thickness of the layer that freezes and thaws, cells. */
  layer: number;
}

export function createBoulders(state: HeaveState, setup: BoulderSetup, rng: () => number): Boulders {
  const { nx, ny } = state.params;
  if (!Number.isInteger(setup.count) || setup.count < 0 || setup.count > 20000) throw new RangeError(`count must be a whole number from 0 to 20000, got ${setup.count}`);
  if (!(setup.dMin > 0 && setup.d0 > 0 && setup.dMax >= setup.dMin)) throw new RangeError("boulder sizes must be positive, with dMax at least dMin");
  const b: Boulders = { x: new Float32Array(setup.count), y: new Float32Array(setup.count), d: new Float32Array(setup.count), mobility: new Float32Array(setup.count) };
  for (let k = 0; k < setup.count; k++) {
    b.x[k] = rng() * nx;
    b.y[k] = rng() * ny;
    b.d[k] = sampleDiameter(rng(), setup.dMin, setup.d0, setup.dMax);
    b.mobility[k] = mobilityOf(b.d[k], setup.layer);
  }
  resolveContacts(b, nx, ny, 20);
  return b;
}

function wrap(v: number, n: number): number {
  return ((v % n) + n) % n;
}

/** Bilinear value of a periodic field given at cell centres. */
export function sampleField(f: Float32Array, nx: number, ny: number, x: number, y: number): number {
  const fx = x - 0.5;
  const fy = y - 0.5;
  const i0 = Math.floor(fx);
  const j0 = Math.floor(fy);
  const tx = fx - i0;
  const ty = fy - j0;
  const i = wrap(i0, nx);
  const j = wrap(j0, ny);
  const i1 = i + 1 === nx ? 0 : i + 1;
  const j1 = j + 1 === ny ? 0 : j + 1;
  return (1 - ty) * ((1 - tx) * f[j * nx + i] + tx * f[j * nx + i1]) + ty * ((1 - tx) * f[j1 * nx + i] + tx * f[j1 * nx + i1]);
}

const RINGS = 4;
const SPOKES = 12;

/** Mean of a field over a disc: equal-area rings, evenly spaced spokes. */
export function discMean(f: Float32Array, nx: number, ny: number, x: number, y: number, radius: number): number {
  if (radius < 0.5) return sampleField(f, nx, ny, x, y);
  let sum = 0;
  for (let r = 0; r < RINGS; r++) {
    const rho = radius * Math.sqrt((r + 0.5) / RINGS);
    const turn = (Math.PI * r) / SPOKES;
    for (let s = 0; s < SPOKES; s++) {
      const a = turn + (2 * Math.PI * s) / SPOKES;
      sum += sampleField(f, nx, ny, x + rho * Math.cos(a), y + rho * Math.sin(a));
    }
  }
  return sum / (RINGS * SPOKES);
}

/** Push overlapping discs apart. Returns the largest overlap left, cells. */
export function resolveContacts(b: Boulders, nx: number, ny: number, sweeps = 4): number {
  const n = b.x.length;
  let worst = 0;
  for (let sweep = 0; sweep < sweeps; sweep++) {
    worst = 0;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        let dx = b.x[q] - b.x[p];
        let dy = b.y[q] - b.y[p];
        if (dx > nx / 2) dx -= nx;
        else if (dx < -nx / 2) dx += nx;
        if (dy > ny / 2) dy -= ny;
        else if (dy < -ny / 2) dy += ny;
        const reach = 0.5 * (b.d[p] + b.d[q]);
        if (Math.abs(dx) >= reach || Math.abs(dy) >= reach) continue;
        const dist = Math.hypot(dx, dy);
        const overlap = reach - dist;
        if (overlap <= 0) continue;
        if (overlap > worst) worst = overlap;
        // Share the push by area: the heavier rock moves less.
        const ap = b.d[p] * b.d[p];
        const aq = b.d[q] * b.d[q];
        const ux = dist > 1e-6 ? dx / dist : 1;
        const uy = dist > 1e-6 ? dy / dist : 0;
        const mp = (overlap * aq) / (ap + aq);
        const mq = (overlap * ap) / (ap + aq);
        b.x[p] = wrap(b.x[p] - ux * mp, nx);
        b.y[p] = wrap(b.y[p] - uy * mp, ny);
        b.x[q] = wrap(b.x[q] + ux * mq, nx);
        b.y[q] = wrap(b.y[q] + uy * mq, ny);
      }
    }
    if (worst < 1e-3) break;
  }
  return worst;
}

/**
 * Move the boulders through one cycle. Call right after `step(state)`: it
 * reads the gradient, uplift and axis fields that step left in `state.work`.
 */
export function stepBoulders(b: Boulders, state: HeaveState): void {
  const p = state.params;
  const { nx, ny } = p;
  const { gx, gy, u, ax, ay } = state.work;
  const rng = state.rng;
  const field = state.slopeField;
  for (let k = 0; k < b.x.length; k++) {
    const m = b.mobility[k];
    if (m === 0) continue;
    const r = 0.5 * b.d[k];
    let dx = p.kls * discMean(gx, nx, ny, b.x[k], b.y[k], r);
    let dy = p.kls * discMean(gy, nx, ny, b.x[k], b.y[k], r);
    if (p.ksq > 0) {
      const up = discMean(u, nx, ny, b.x[k], b.y[k], r);
      const c = Math.min(ny - 1, Math.floor(b.y[k])) * nx + Math.min(nx - 1, Math.floor(b.x[k]));
      const phi = 2 * Math.PI * rng();
      const sign = rng() < 0.5 ? -1 : 1;
      dx += p.ksq * up * (p.csq * sign * ax[c] + (1 - p.csq) * Math.cos(phi));
      dy += p.ksq * up * (p.csq * sign * ay[c] + (1 - p.csq) * Math.sin(phi));
    }
    if (p.kslope > 0) {
      dx += p.kslope * (field ? discMean(field.gx, nx, ny, b.x[k], b.y[k], r) : p.slopeX);
      dy += p.kslope * (field ? discMean(field.gy, nx, ny, b.x[k], b.y[k], r) : p.slopeY);
    }
    const here = state.activity ? state.activity[Math.min(ny - 1, Math.floor(b.y[k])) * nx + Math.min(nx - 1, Math.floor(b.x[k]))] : 1;
    const step = Math.hypot(dx, dy) * m * here;
    const cap = step > 3 ? 3 / step : 1;
    b.x[k] = wrap(b.x[k] + dx * m * here * cap, nx);
    b.y[k] = wrap(b.y[k] + dy * m * here * cap, ny);
  }
  resolveContacts(b, nx, ny);
}

/**
 * Boulders per unit area on the highest ground over that on the lowest, as
 * the survey measures it. `z` is the relief per cell; `tail` the share of the
 * ground counted as ridge and as trough.
 */
export function boulderRidgeTrough(b: Boulders, z: Float32Array, nx: number, ny: number, tail: number): { ratio: number; ridge: number; trough: number } {
  const sorted = Float32Array.from(z).sort();
  const n = Math.max(1, Math.round(tail * sorted.length));
  const lo = sorted[n - 1];
  const hi = sorted[sorted.length - n];
  let ridge = 0;
  let trough = 0;
  for (let k = 0; k < b.x.length; k++) {
    const c = Math.min(ny - 1, Math.floor(b.y[k])) * nx + Math.min(nx - 1, Math.floor(b.x[k]));
    if (z[c] >= hi) ridge++;
    else if (z[c] <= lo) trough++;
  }
  return { ratio: trough === 0 ? Infinity : ridge / trough, ridge, trough };
}
