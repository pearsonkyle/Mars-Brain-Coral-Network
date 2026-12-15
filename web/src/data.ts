/** Data types and pure helpers for the explorer. Everything here is unit-tested. */

export type Segment = [number, number];
export type Nullable = number | null;

export interface IceCase {
  perihelion: number;
  obliquity: number;
  /** Latitude bands where the equilibrium ice table is within 1 m of the surface. */
  ice: Segment[];
  /** Latitude bands where ice at 2 cm passes 250 K at least once a year. */
  brine: Segment[];
  z_ice: Nullable[];
  cycles250: Nullable[];
  tmax2cm: Nullable[];
}

export interface IceData {
  lat: number[];
  obliquities: number[];
  perihelia: number[];
  cases: IceCase[];
  surfaces?: { lat: number[]; names: string[]; obliquities: number[]; z_ice: Nullable[][][] };
}

export interface DetectionPoint {
  lat: number;
  lon: number;
  kind: "confirmed" | "candidate";
}

export interface Rate {
  lat: number[];
  rate: number[];
  n: number[];
}

export interface Detections {
  points: DetectionPoint[];
  rate: Rate;
  band: Segment;
  n_searched: number;
}

const DEG = Math.PI / 180;
/** The narrowest band drawn, so a band from a single latitude sample is still visible. */
const MIN_BAND_DEG = 1;

/**
 * Convert planetocentric latitude and east longitude to a point on a three.js sphere.
 * Matches SphereGeometry's UV layout, so an equirectangular map centred on 0° lines up.
 */
export function latLonToVector(lat: number, lon: number, radius: number): [number, number, number] {
  if (!Number.isFinite(lat) || lat < -90 || lat > 90) throw new RangeError(`latitude ${lat} out of range`);
  if (!Number.isFinite(lon)) throw new RangeError(`longitude ${lon} is not finite`);
  const u = ((((lon + 180) % 360) + 360) % 360) / 360;
  const phi = u * 2 * Math.PI;
  const c = Math.cos(lat * DEG);
  return [-Math.cos(phi) * c * radius, Math.sin(lat * DEG) * radius, Math.sin(phi) * c * radius];
}

/** Polar angle (from the north pole) and length, in radians, for a latitude band. */
export function segmentToTheta([a, b]: Segment): { start: number; length: number } {
  const lo = Math.min(a, b);
  const hi = Math.max(Math.max(a, b), lo + MIN_BAND_DEG);
  return { start: (90 - hi) * DEG, length: (hi - lo) * DEG };
}

/** Edge of the model grid (the thermal runs cover 70°S to 70°N). */
export const MODEL_LAT_LIMIT = 70;

/** Ice that is stable at the grid edge stays stable to the pole, so carry those bands to ±90°. */
export function extendToPoles(segments: Segment[]): Segment[] {
  return segments.map(([a, b]) => [a <= -MODEL_LAT_LIMIT ? -90 : a, b >= MODEL_LAT_LIMIT ? 90 : b]);
}

export function findCase(data: IceData, perihelion: number, obliquity: number): IceCase | undefined {
  return data.cases.find((c) => c.perihelion === perihelion && Math.abs(c.obliquity - obliquity) < 1e-6);
}

export function nearestObliquity(values: number[], target: number): number {
  return values.reduce((best, v) => (Math.abs(v - target) < Math.abs(best - target) ? v : best), values[0]);
}

/** Detection rate inside a latitude band, weighted by the number of images searched. */
export function bandSummary(rate: Rate, [lo, hi]: Segment): { rate: number; images: number } {
  let hits = 0;
  let images = 0;
  rate.lat.forEach((lat, i) => {
    if (lat >= lo && lat <= hi) {
      hits += rate.rate[i] * rate.n[i];
      images += rate.n[i];
    }
  });
  return { rate: images ? hits / images : 0, images };
}

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  return (await res.json()) as T;
}

export async function loadData(): Promise<{ ice: IceData; detections: Detections }> {
  const [ice, detections] = await Promise.all([
    getJson<IceData>("data/ice.json"),
    getJson<Detections>("data/detections.json"),
  ]);
  return { ice, detections };
}

export interface HistoryFrame {
  /** kyr from J2000; negative is the past. */
  t: number;
  obl: number;
  e: number;
  lsp: number;
  ice: Segment[];
  brine: Segment[];
}

export interface History {
  source: string;
  frame_kyr: number;
  mars_years_per_frame: number;
  lat: number[];
  frames: HistoryFrame[];
  summary: Record<string, number[]>;
}

export function inSegments(lat: number, segs: Segment[]): boolean {
  return segs.some(([a, b]) => lat >= a && lat <= b);
}

/**
 * Running count, per latitude, of frames where both ice is within 1 m and ice at 2 cm passes 250 K.
 * Row k holds the counts over frames 0..k-1, so row k minus row j covers frames j..k-1.
 */
export function freezeThawPrefix(history: Pick<History, "lat" | "frames">): Uint16Array[] {
  const rows: Uint16Array[] = [new Uint16Array(history.lat.length)];
  history.frames.forEach((f, k) => {
    const next = Uint16Array.from(rows[k]);
    history.lat.forEach((lat, i) => {
      if (inSegments(lat, f.ice) && inSegments(lat, f.brine)) next[i] += 1;
    });
    rows.push(next);
  });
  return rows;
}

/** Index of the frame nearest a time in kyr. Frames are in time order. */
export function frameIndexAt(frames: HistoryFrame[], tKyr: number): number {
  let best = 0;
  frames.forEach((f, i) => {
    if (Math.abs(f.t - tKyr) < Math.abs(frames[best].t - tKyr)) best = i;
  });
  return best;
}

export async function loadHistory(): Promise<History> {
  return getJson<History>("data/history.json");
}

/** Overlap of two sets of inclusive latitude bands. */
export function intersectSegments(a: Segment[], b: Segment[]): Segment[] {
  const out: Segment[] = [];
  for (const [a0, a1] of a) {
    for (const [b0, b1] of b) {
      const lo = Math.max(a0, b0);
      const hi = Math.min(a1, b1);
      if (lo <= hi) out.push([lo, hi]);
    }
  }
  return out.sort((p, q) => p[0] - q[0]);
}

/** Bands of `a` outside every band of `b`, on a latitude grid with spacing `step`. */
export function subtractSegments(a: Segment[], b: Segment[], step = 1): Segment[] {
  let pieces: Segment[] = a.map(([lo, hi]) => [lo, hi]);
  for (const [b0, b1] of b) {
    pieces = pieces.flatMap(([lo, hi]): Segment[] => {
      if (b1 < lo || b0 > hi) return [[lo, hi]];
      const keep: Segment[] = [];
      if (b0 - step >= lo) keep.push([lo, b0 - step]);
      if (b1 + step <= hi) keep.push([b1 + step, hi]);
      return keep;
    });
  }
  return pieces;
}
