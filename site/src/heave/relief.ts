/**
 * The ground surface over a sorted pattern, and what wears it afterwards.
 *
 * Sorting leaves stone domains standing a little above soil domains. Two
 * later processes then act on that surface without moving the stones:
 *
 *  - sublimation: ice-rich ground loses ice and sinks where no stones cover
 *    it; a stone cover insulates what lies under it. This deepens the troughs;
 *  - wind and creep: the surface relaxes by diffusion, which rounds the hard
 *    edges of the stone domains. `lengthCells` is the distance over which
 *    relief is smeared (a Gaussian of that standard deviation).
 *
 * Heights are in metres; horizontal distances in cells.
 */
import { boxMean } from "./model";

/** Height of a full stone domain above bare soil per metre of freezing layer (Kessler et al. 2001: 0.3 m on about 1 m). */
export const RELIEF_PER_LAYER = 0.3;

function nonNegative(v: number, name: string): void {
  if (!Number.isFinite(v) || v < 0) throw new RangeError(`${name} must be zero or more, got ${v}`);
}

/** Share of each cell that stones cover against sublimation, 0 to 1 (full at half the deepest stack). */
export function armour(count: ArrayLike<number>, nx: number, ny: number, hMax: number): Float32Array {
  const a = boxMean(count, nx, ny, 1, new Float32Array(nx * ny), new Float32Array(nx * ny));
  for (let k = 0; k < a.length; k++) a[k] = Math.min(1, a[k] / (0.5 * hMax));
  return a;
}

/** Surface left by sorting alone: stone domains `heightM` above bare soil. */
export function sortedRelief(count: ArrayLike<number>, nx: number, ny: number, hMax: number, heightM: number): Float32Array {
  nonNegative(heightM, "height");
  const z = armour(count, nx, ny, hMax);
  for (let k = 0; k < z.length; k++) z[k] *= heightM;
  return z;
}

/** Lower the ground by `lossM` where it is bare and not at all under a full stone cover. */
export function sublimate(z: Float32Array, cover: Float32Array, lossM: number): Float32Array {
  nonNegative(lossM, "ice loss");
  for (let k = 0; k < z.length; k++) z[k] -= lossM * (1 - cover[k]);
  return z;
}

/** Diffuse the surface until relief is smeared over `lengthCells` (periodic; the mean height is kept). */
export function diffuse(z: Float32Array, nx: number, ny: number, lengthCells: number): Float32Array {
  nonNegative(lengthCells, "smoothing length");
  if (lengthCells === 0) return z;
  // Explicit steps of dz = d ∇²z smear by sqrt(2 d n) cells; d stays under the stable 0.25.
  const steps = Math.ceil((lengthCells * lengthCells) / (2 * 0.2));
  const d = (lengthCells * lengthCells) / (2 * steps);
  const tmp = new Float32Array(z.length);
  for (let s = 0; s < steps; s++) {
    for (let j = 0; j < ny; j++) {
      const up = ((j + 1) % ny) * nx;
      const dn = ((j - 1 + ny) % ny) * nx;
      const row = j * nx;
      for (let i = 0; i < nx; i++) {
        const r = i + 1 === nx ? 0 : i + 1;
        const l = i === 0 ? nx - 1 : i - 1;
        tmp[row + i] = z[row + i] + d * (z[row + r] + z[row + l] + z[up + i] + z[dn + i] - 4 * z[row + i]);
      }
    }
    z.set(tmp);
  }
  return z;
}

export interface ReliefStats {
  /** Height of the 95th percentile above the 5th, m. */
  range: number;
  std: number;
  /** Steepest slope between neighbouring cells, degrees (needs the cell size). */
  maxSlopeDeg: number;
}

export function reliefStats(z: Float32Array, nx: number, ny: number, cellM: number): ReliefStats {
  if (!(cellM > 0)) throw new RangeError(`cell size must be positive, got ${cellM}`);
  const sorted = Float32Array.from(z).sort();
  let mean = 0;
  for (let k = 0; k < z.length; k++) mean += z[k];
  mean /= z.length;
  let v = 0;
  let steep = 0;
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const c = j * nx + i;
      v += (z[c] - mean) ** 2;
      steep = Math.max(steep, Math.abs(z[j * nx + ((i + 1) % nx)] - z[c]), Math.abs(z[((j + 1) % ny) * nx + i] - z[c]));
    }
  }
  return {
    range: sorted[Math.floor(0.95 * (sorted.length - 1))] - sorted[Math.floor(0.05 * (sorted.length - 1))],
    std: Math.sqrt(v / z.length),
    maxSlopeDeg: (Math.atan(steep / cellM) * 180) / Math.PI,
  };
}

/** Grey shaded relief lit from the upper left, as an orbital image would show it. */
export function shade(z: Float32Array, nx: number, ny: number, cellM: number, rgba: Uint8ClampedArray, exaggerate = 1): void {
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const c = j * nx + i;
      const dzdx = (z[j * nx + ((i + 1) % nx)] - z[j * nx + ((i - 1 + nx) % nx)]) / (2 * cellM);
      const dzdy = (z[((j + 1) % ny) * nx + i] - z[((j - 1 + ny) % ny) * nx + i]) / (2 * cellM);
      // Sun 35° above the horizon in the upper left.
      const lit = (0.574 + exaggerate * 0.579 * (-dzdx - dzdy)) / Math.sqrt(1 + exaggerate * exaggerate * (dzdx * dzdx + dzdy * dzdy));
      const g = Math.max(0, Math.min(1, 0.25 + 0.85 * lit));
      const o = 4 * c;
      rgba[o] = 232 * g;
      rgba[o + 1] = 196 * g;
      rgba[o + 2] = 160 * g;
      rgba[o + 3] = 255;
    }
  }
}
