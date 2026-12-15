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
