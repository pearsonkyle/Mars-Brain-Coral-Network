/**
 * Sorted patterned ground after Kessler & Werner (2003, Science 299, 380).
 *
 * Stones are points on a plane (an active layer seen from above); a lattice
 * of cells one stone wide counts how deep they are stacked. Each iteration is
 * one freeze-thaw cycle and moves every stone by three rules:
 *
 *  1. lateral sorting: towards higher stone concentration, the concentration
 *     averaged over a radius `dls` with inverse-distance weights;
 *  2. squeezing: a random step, proportional to the uplift of the stone domain
 *     it sits in, biased along the axis of that domain by `csq`;
 *  3. frost creep: downslope, the top stone of a stack only.
 *
 * Everything is in cell units, so the same run stands for any body once
 * `scales.ts` says how many metres a cell is and how many real freeze-thaw
 * cycles one iteration takes. The paper's supplement (the exact uplift and
 * axis rules) was not available: rule 2 is our reading of its main text.
 */
import { makeRng } from "./rng";

export interface HeaveParams {
  /** Grid size in cells. The domain is periodic. */
  nx: number;
  ny: number;
  /** Mean stack depth as a fraction of `hMax` (the paper's stone concentration). */
  fill: number;
  /** Deepest stack of stones a cell holds (depth reached by freeze-thaw). */
  hMax: number;
  /** Lateral sorting radius, cells. */
  dls: number;
  /** Lateral sorting constant, cells² per cycle. */
  kls: number;
  /** Squeezing radius, cells. */
  dsq: number;
  /** Squeezing step at full uplift, cells per cycle. */
  ksq: number;
  /** Confinement of squeezed stones to the domain axis, 0 to 1. */
  csq: number;
  /** Regional surface gradient (rise over run), pointing downhill. */
  slopeX: number;
  slopeY: number;
  /** Frost creep, cells per cycle per unit gradient. */
  kslope: number;
  seed: number;
}

/**
 * Kessler & Werner's Figure 3 values with a cell of 0.1 m: D_ls 0.5 m,
 * K_ls 0.005 m² per cycle, D_sq 0.2 m, K_sq·dw 0.002 m³ per cycle (0.2 m, two
 * cells, at full uplift), 20 stones deep. `kslope` is not given in the paper;
 * 20 puts the change from islands to stripes near its 10°.
 */
export const KW2003: HeaveParams = {
  nx: 128,
  ny: 128,
  fill: 0.3,
  hMax: 20,
  dls: 5,
  kls: 0.5,
  dsq: 2,
  ksq: 2,
  csq: 0,
  slopeX: 0,
  slopeY: 0,
  kslope: 20,
  seed: 1,
};

export interface HeaveState {
  params: HeaveParams;
  /** Stone positions, cells. */
  x: Float32Array;
  y: Float32Array;
  /** Stones per cell. */
  count: Int32Array;
  cycle: number;
  rng: () => number;
  /** Optional gradient per cell (from a DEM); replaces the regional slope. */
  slopeField?: { gx: Float32Array; gy: Float32Array };
  /**
   * Optional share of full freeze-thaw activity per cell, 0 to 1: every step a
   * stone takes is multiplied by the value where it sits (no ground ice, no heave).
   */
  activity?: Float32Array;
  kernel: Kernel;
  work: { s: Float32Array; gx: Float32Array; gy: Float32Array; u: Float32Array; ax: Float32Array; ay: Float32Array; tmp: Float32Array; a: Float32Array; b: Float32Array; c: Float32Array };
}

export interface Kernel {
  dx: Int32Array;
  dy: Int32Array;
  w: Float32Array;
}

export function validateParams(p: HeaveParams): void {
  const int = (v: number, lo: number, hi: number, name: string) => {
    if (!Number.isInteger(v) || v < lo || v > hi) throw new RangeError(`${name} must be a whole number from ${lo} to ${hi}, got ${v}`);
  };
  const num = (v: number, lo: number, hi: number, name: string) => {
    if (!Number.isFinite(v) || v < lo || v > hi) throw new RangeError(`${name} must be from ${lo} to ${hi}, got ${v}`);
  };
  int(p.nx, 8, 1024, "nx");
  int(p.ny, 8, 1024, "ny");
  int(p.hMax, 1, 200, "hMax");
  num(p.fill, 0, 1, "fill");
  num(p.dls, 1, 32, "dls");
  num(p.kls, 0, 10, "kls");
  num(p.dsq, 1, 32, "dsq");
  num(p.ksq, 0, 10, "ksq");
  num(p.csq, 0, 1, "csq");
  num(p.slopeX, -5, 5, "slopeX");
  num(p.slopeY, -5, 5, "slopeY");
  num(p.kslope, 0, 100, "kslope");
  if (!Number.isFinite(p.seed)) throw new RangeError("seed must be a number");
}

/** Inverse-distance weights inside a radius, summing to one. */
export function sortingKernel(radius: number): Kernel {
  const r = Math.floor(radius);
  const dx: number[] = [];
  const dy: number[] = [];
  const w: number[] = [];
  let sum = 0;
  for (let j = -r; j <= r; j++) {
    for (let i = -r; i <= r; i++) {
      const d = Math.hypot(i, j);
      if (d > radius) continue;
      const v = 1 / Math.max(d, 0.5);
      dx.push(i);
      dy.push(j);
      w.push(v);
      sum += v;
    }
  }
  return { dx: Int32Array.from(dx), dy: Int32Array.from(dy), w: Float32Array.from(w.map((v) => v / sum)) };
}

export function createState(params: HeaveParams, positions?: { x: Float32Array; y: Float32Array }): HeaveState {
  validateParams(params);
  const { nx, ny } = params;
  const rng = makeRng(params.seed);
  const n = positions ? positions.x.length : Math.round(params.fill * params.hMax * nx * ny);
  const x = new Float32Array(n);
  const y = new Float32Array(n);
  const count = new Int32Array(nx * ny);
  for (let k = 0; k < n; k++) {
    let px = Math.fround(positions ? positions.x[k] : rng() * nx);
    let py = Math.fround(positions ? positions.y[k] : rng() * ny);
    if (!Number.isFinite(px) || !Number.isFinite(py)) throw new RangeError("stone positions must be finite");
    if (!(px >= 0 && px < nx)) px = Math.fround(((px % nx) + nx) % nx) % nx;
    if (!(py >= 0 && py < ny)) py = Math.fround(((py % ny) + ny) % ny) % ny;
    x[k] = px;
    y[k] = py;
    count[cellOf(px, py, nx, ny)]++;
  }
  const f = () => new Float32Array(nx * ny);
  return {
    params,
    x,
    y,
    count,
    cycle: 0,
    rng,
    kernel: sortingKernel(params.dls),
    work: { s: f(), gx: f(), gy: f(), u: f(), ax: f(), ay: f(), tmp: f(), a: f(), b: f(), c: f() },
  };
}

function cellOf(px: number, py: number, nx: number, ny: number): number {
  let i = Math.floor(px);
  let j = Math.floor(py);
  if (i >= nx) i = nx - 1;
  if (j >= ny) j = ny - 1;
  return j * nx + i;
}

/** Periodic convolution of the stone counts with the sorting kernel. */
export function smoothCounts(count: ArrayLike<number>, nx: number, ny: number, kernel: Kernel, out: Float32Array): Float32Array {
  out.fill(0);
  const { dx, dy, w } = kernel;
  for (let k = 0; k < w.length; k++) {
    const wk = w[k];
    const ox = dx[k];
    const oy = dy[k];
    for (let j = 0; j < ny; j++) {
      const row = j * nx;
      const srow = ((j + oy + ny) % ny) * nx;
      for (let i = 0; i < nx; i++) {
        let si = i + ox;
        if (si < 0) si += nx;
        else if (si >= nx) si -= nx;
        out[row + i] += wk * count[srow + si];
      }
    }
  }
  return out;
}

/** Periodic central differences, per cell. */
export function gradient(f: Float32Array, nx: number, ny: number, gx: Float32Array, gy: Float32Array): void {
  for (let j = 0; j < ny; j++) {
    const up = ((j + 1) % ny) * nx;
    const dn = ((j - 1 + ny) % ny) * nx;
    const row = j * nx;
    for (let i = 0; i < nx; i++) {
      const r = i + 1 === nx ? 0 : i + 1;
      const l = i === 0 ? nx - 1 : i - 1;
      gx[row + i] = 0.5 * (f[row + r] - f[row + l]);
      gy[row + i] = 0.5 * (f[up + i] - f[dn + i]);
    }
  }
}

/** Periodic box mean of half-width r (two running-sum passes). */
export function boxMean(src: ArrayLike<number>, nx: number, ny: number, r: number, tmp: Float32Array, out: Float32Array): Float32Array {
  const w = 2 * r + 1;
  for (let j = 0; j < ny; j++) {
    const row = j * nx;
    let acc = 0;
    for (let i = -r; i <= r; i++) acc += src[row + ((i + nx) % nx)];
    for (let i = 0; i < nx; i++) {
      tmp[row + i] = acc / w;
      acc += src[row + ((i + r + 1) % nx)] - src[row + ((i - r + nx) % nx)];
    }
  }
  for (let i = 0; i < nx; i++) {
    let acc = 0;
    for (let j = -r; j <= r; j++) acc += tmp[((j + ny) % ny) * nx + i];
    for (let j = 0; j < ny; j++) {
      out[j * nx + i] = acc / w;
      acc += tmp[((j + r + 1) % ny) * nx + i] - tmp[((j - r + ny) % ny) * nx + i];
    }
  }
  return out;
}

/**
 * Uplift (0 to 1) and long-axis direction of the stone domain at every cell.
 * Uplift grows with the thickness and the width of the domain: it is the
 * stack depth averaged over `dsq`, as a fraction of `hMax`. The axis is the
 * direction along which the smoothed concentration changes least.
 */
export function squeezeFields(state: HeaveState): void {
  const { nx, ny, dsq, hMax } = state.params;
  const { u, ax, ay, tmp, gx, gy, a, b, c } = state.work;
  const r = Math.max(1, Math.round(dsq));
  boxMean(state.count, nx, ny, r, tmp, u);
  for (let k = 0; k < u.length; k++) u[k] = Math.min(1, u[k] / hMax);
  // Structure tensor of the sorting gradient, averaged over the same radius.
  for (let k = 0; k < u.length; k++) {
    a[k] = gx[k] * gx[k];
    b[k] = gx[k] * gy[k];
    c[k] = gy[k] * gy[k];
  }
  boxMean(a, nx, ny, r, tmp, ax);
  a.set(ax);
  boxMean(b, nx, ny, r, tmp, ax);
  b.set(ax);
  boxMean(c, nx, ny, r, tmp, ax);
  c.set(ax);
  for (let k = 0; k < u.length; k++) {
    const theta = 0.5 * Math.atan2(2 * b[k], a[k] - c[k]);
    ax[k] = -Math.sin(theta);
    ay[k] = Math.cos(theta);
  }
}

/** One freeze-thaw cycle. Returns the number of stones that moved. */
export function step(state: HeaveState): number {
  const p = state.params;
  const { nx, ny, hMax } = p;
  const { s, gx, gy, u, ax, ay } = state.work;
  const { x, y, count, rng } = state;
  smoothCounts(count, nx, ny, state.kernel, s);
  gradient(s, nx, ny, gx, gy);
  const squeeze = p.ksq > 0;
  if (squeeze) squeezeFields(state);
  const field = state.slopeField;
  const creep = p.kslope > 0 && (field !== undefined || p.slopeX !== 0 || p.slopeY !== 0);
  const activity = state.activity;
  const maxStep = 3;
  let moved = 0;
  for (let k = 0; k < x.length; k++) {
    const c0 = cellOf(x[k], y[k], nx, ny);
    if (activity && activity[c0] === 0) continue;
    let dx = p.kls * gx[c0];
    let dy = p.kls * gy[c0];
    if (squeeze && u[c0] > 0) {
      const phi = 2 * Math.PI * rng();
      const sign = rng() < 0.5 ? -1 : 1;
      const m = p.ksq * u[c0];
      dx += m * (p.csq * sign * ax[c0] + (1 - p.csq) * Math.cos(phi));
      dy += m * (p.csq * sign * ay[c0] + (1 - p.csq) * Math.sin(phi));
    }
    if (creep && rng() * count[c0] < 1) {
      dx += p.kslope * (field ? field.gx[c0] : p.slopeX);
      dy += p.kslope * (field ? field.gy[c0] : p.slopeY);
    }
    if (activity) {
      dx *= activity[c0];
      dy *= activity[c0];
    }
    const d = Math.hypot(dx, dy);
    if (d === 0) continue;
    if (d > maxStep) {
      dx *= maxStep / d;
      dy *= maxStep / d;
    }
    // Positions are stored as 32-bit floats: round first, so the cell counted is the cell stored.
    let px = Math.fround(x[k] + dx);
    let py = Math.fround(y[k] + dy);
    if (px < 0) px = Math.fround(px + nx);
    if (px >= nx) px = Math.fround(px - nx);
    if (py < 0) py = Math.fround(py + ny);
    if (py >= ny) py = Math.fround(py - ny);
    if (!(px >= 0 && px < nx && py >= 0 && py < ny)) continue;
    const c1 = cellOf(px, py, nx, ny);
    if (c1 !== c0) {
      if (count[c1] >= hMax) continue;
      count[c0]--;
      count[c1]++;
    }
    x[k] = px;
    y[k] = py;
    moved++;
  }
  state.cycle++;
  return moved;
}

export function run(state: HeaveState, cycles: number): HeaveState {
  for (let i = 0; i < cycles; i++) step(state);
  return state;
}
