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
  /** Per-latitude state codes, base64 (see decodeState): 250 K and 273 K thresholds. */
  s: string;
  s273: string;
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
  /** candidate with under 0.5% of the image segmented (lower purity); mapped, not used for the bands */
  weak?: boolean;
}

export interface Rate {
  lat: number[];
  rate: number[];
  n: number[];
}

export interface Band {
  name: "north" | "south";
  range: Segment;
  confirmed: number;
  candidates?: number;
  /** confirmed + strong candidates inside the band */
  in_band?: number;
}

export interface Detections {
  points: DetectionPoint[];
  rate: Rate;
  bands: Band[];
  n_searched: number;
}

const DEG = Math.PI / 180;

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
  /** Per-latitude state codes, base64 (see decodeState): 250 K and 273 K thresholds. */
  s: string;
  s273: string;
}

export interface History {
  source: string;
  frame_kyr: number;
  mars_years_per_frame: number;
  lat: number[];
  frames: HistoryFrame[];
  summary: Record<string, number[]>;
}

/**
 * State codes, one byte per latitude: 0 no ice within 1 m; 1 shallow ice that stays below 250 K;
 * 2 + n shallow ice whose top passes 250 K n times a Mars year.
 */
export function decodeState(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export const hasIce = (code: number): boolean => code > 0;
export const cyclesOf = (code: number): number => (code >= 2 ? code - 2 : 0);

/** Mean freeze–thaw cycles a year over the latitudes inside a band. */
export function bandCycles(codes: Uint8Array, lat: number[], [lo, hi]: Segment): number {
  let sum = 0;
  let n = 0;
  lat.forEach((l, i) => {
    if (l >= lo && l <= hi) {
      sum += cyclesOf(codes[i]);
      n += 1;
    }
  });
  return n ? sum / n : 0;
}

/** Northern edge of shallow ice in the northern hemisphere, or undefined if there is none. */
export function northIceEdge(codes: Uint8Array, lat: number[]): number | undefined {
  let edge: number | undefined;
  for (let i = lat.length - 1; i >= 0 && lat[i] >= 0; i--) {
    if (!hasIce(codes[i])) break;
    edge = lat[i];
  }
  return edge;
}

/** Running totals of cycles a year per latitude: row k sums frames 0..k-1. */
export function cyclesPrefix(states: Uint8Array[], nLat: number): Float32Array[] {
  const rows: Float32Array[] = [new Float32Array(nLat)];
  states.forEach((codes, k) => {
    const next = Float32Array.from(rows[k]);
    for (let i = 0; i < nLat; i++) next[i] += cyclesOf(codes[i]);
    rows.push(next);
  });
  return rows;
}

const RAMP: [number, number, number][] = [
  [253, 212, 158],
  [252, 141, 89],
  [227, 74, 51],
  [179, 0, 0],
];

/** Sequential light-to-dark orange-red for 1..max cycles; values past max take the darkest step. */
export function cycleColor(n: number, max: number): [number, number, number] {
  const f = Math.min(1, Math.max(0, (n - 1) / Math.max(1, max - 1))) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(f));
  const t = f - i;
  return RAMP[i].map((c, k) => Math.round(c + (RAMP[i + 1][k] - c) * t)) as [number, number, number];
}

export const rgb = ([r, g, b]: [number, number, number]): string => `rgb(${r}, ${g}, ${b})`;

/** Index of the frame nearest a time in kyr. Frames are in time order. */
export function frameIndexAt(frames: HistoryFrame[], tKyr: number): number {
  let best = 0;
  frames.forEach((f, i) => {
    if (Math.abs(f.t - tKyr) < Math.abs(frames[best].t - tKyr)) best = i;
  });
  return best;
}

export type Threshold = 250 | 273;
export const stateKey = (t: Threshold): "s" | "s273" => (t === 250 ? "s" : "s273");

export interface MapLayer {
  max: number;
  log: boolean;
  unit: string;
  /** base64 bytes, rows north to south, columns from 180°W; 0 means none, 1..255 scale to max. */
  data: string;
}

export interface Maps {
  lat: number[];
  lon: number[];
  triple_point_pa: number;
  layers: Record<string, MapLayer>;
}

/** Value a map byte stands for. */
export function mapValue(layer: MapLayer, byte: number): number {
  if (byte === 0) return 0;
  const f = (byte - 1) / 254;
  return layer.log ? Math.expm1(f * Math.log1p(layer.max)) : f * layer.max;
}

export async function loadMaps(): Promise<Maps> {
  return getJson<Maps>("data/maps.json");
}

export async function loadHistory(): Promise<History> {
  return getJson<History>("data/history.json");
}

