/**
 * Settings larger than one patch of uniform ground: an edge between ground
 * that freezes and thaws and ground that does not, and the floor of a crater.
 */
import { boxMean, type HeaveState } from "./model";

function check(v: number, lo: number, hi: number, name: string): void {
  if (!Number.isFinite(v) || v < lo || v > hi) throw new RangeError(`${name} must be from ${lo} to ${hi}, got ${v}`);
}

/**
 * Activity that falls from 1 on the left to 0 on the right across an edge at
 * `edgeX` (cells), over `width` cells (a cosine ramp). The domain is periodic,
 * so a second, sharp edge sits at x = 0; measure away from it.
 */
export function edgeActivity(nx: number, ny: number, edgeX: number, width: number): Float32Array {
  check(edgeX, 0, nx, "edgeX");
  check(width, 0, nx, "width");
  const a = new Float32Array(nx * ny);
  for (let i = 0; i < nx; i++) {
    const t = width === 0 ? (i + 0.5 < edgeX ? 0 : 1) : Math.min(1, Math.max(0, (i + 0.5 - edgeX) / width + 0.5));
    const v = 0.5 * (1 + Math.cos(Math.PI * t));
    for (let j = 0; j < ny; j++) a[j * nx + i] = v;
  }
  return a;
}

export interface Crater {
  slope: { gx: Float32Array; gy: Float32Array };
  activity: Float32Array;
  /** Radius of the floor, cells. */
  radius: number;
}

/**
 * A bowl: the ground falls towards the centre with a gradient that grows in
 * proportion to the distance from it, reaching tan(`rimDeg`) at the edge of
 * the floor (a paraboloid). Outside the floor nothing moves.
 */
export function craterFloor(nx: number, ny: number, rimDeg: number, radius = 0.46 * Math.min(nx, ny)): Crater {
  check(rimDeg, 0, 45, "rim slope");
  check(radius, 4, 0.5 * Math.min(nx, ny), "radius");
  const gx = new Float32Array(nx * ny);
  const gy = new Float32Array(nx * ny);
  const activity = new Float32Array(nx * ny);
  const g = Math.tan((rimDeg * Math.PI) / 180) / radius;
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const dx = i + 0.5 - nx / 2;
      const dy = j + 0.5 - ny / 2;
      if (Math.hypot(dx, dy) > radius) continue;
      const c = j * nx + i;
      gx[c] = -g * dx; // downhill is towards the centre
      gy[c] = -g * dy;
      activity[c] = 1;
    }
  }
  return { slope: { gx, gy }, activity, radius };
}

/** Mean of `values` per cell in columns grouped `bin` cells wide: a profile across a vertical edge. */
export function columnProfile(values: ArrayLike<number>, nx: number, ny: number, bin: number): number[] {
  check(bin, 1, nx, "bin");
  const out: number[] = [];
  for (let i0 = 0; i0 + bin <= nx; i0 += bin) {
    let sum = 0;
    for (let i = i0; i < i0 + bin; i++) for (let j = 0; j < ny; j++) sum += values[j * nx + i];
    out.push(sum / (bin * ny));
  }
  return out;
}

export interface RingStats {
  /** Inner and outer radius of the ring, as shares of the floor radius. */
  from: number;
  to: number;
  /** Slope at the middle of the ring, degrees. */
  slopeDeg: number;
  /** 0 to 1: how strongly the stone domains share one direction relative to the radius. */
  anisotropy: number;
  /** +1: domains run along the radius (downslope). -1: around the centre (along contours). */
  radialness: number;
}

/**
 * Direction of the stone domains in rings of a crater floor. The gradient of
 * the smoothed stone depth is split into its parts along and around the
 * radius: stripes running downslope have their gradient around the centre.
 */
export function craterRings(state: HeaveState, crater: Crater, rimDeg: number, rings = 4): RingStats[] {
  const { nx, ny } = state.params;
  const f = boxMean(state.count, nx, ny, 1, new Float32Array(nx * ny), new Float32Array(nx * ny));
  const rr = new Float64Array(rings);
  const tt = new Float64Array(rings);
  for (let j = 1; j < ny - 1; j++) {
    for (let i = 1; i < nx - 1; i++) {
      const dx = i + 0.5 - nx / 2;
      const dy = j + 0.5 - ny / 2;
      const r = Math.hypot(dx, dy);
      if (r >= crater.radius - 2 || r < 1) continue;
      const gx = f[j * nx + i + 1] - f[j * nx + i - 1];
      const gy = f[(j + 1) * nx + i] - f[(j - 1) * nx + i];
      const radial = (gx * dx + gy * dy) / r;
      const around = (-gx * dy + gy * dx) / r;
      const k = Math.min(rings - 1, Math.floor((r / crater.radius) * rings));
      rr[k] += radial * radial;
      tt[k] += around * around;
    }
  }
  return Array.from({ length: rings }, (_, k) => {
    const sum = rr[k] + tt[k];
    const radialness = sum > 0 ? (tt[k] - rr[k]) / sum : 0;
    const mid = (k + 0.5) / rings;
    return { from: k / rings, to: (k + 1) / rings, slopeDeg: (Math.atan(Math.tan((rimDeg * Math.PI) / 180) * mid) * 180) / Math.PI, anisotropy: Math.abs(radialness), radialness };
  });
}
