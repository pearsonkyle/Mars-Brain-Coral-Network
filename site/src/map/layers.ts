/**
 * Map layers of one HiRISE image (written by story/make_site_layers.py): per-image measurements with their null
 * ranges, and grids on the classifier's tile grid (valid tiles, THEMIS night temperature) or on a rock-survey
 * orthoimage's own grid (rock density with its mask).
 */

export interface Measurement {
  label: string;
  unit: string;
  source: string;
  inside: number | null;
  around: number | null;
  random_lo: number | null;
  random_hi: number | null;
  /** What the range is: the moved-outline null (default) or a confidence interval. */
  interval?: string;
}

export interface SiteEntry {
  vetting: string | null;
  rows: Measurement[];
  layers: string[];
}

export type SiteIndex = Record<string, SiteEntry>;

interface EncodedGrid {
  encoding: "uint8" | "int8" | "uint16";
  data: string;
  scale?: number;
  missing?: number;
}

export interface NightLayer extends EncodedGrid {
  unit: string;
  label: string;
  images: { ls: number; local_time: number; product: string }[];
}

export interface RocksLayer extends EncodedGrid {
  grid: [number, number];
  unit: string;
  per_count: number;
  label: string;
  kind: string;
  mask: string;
}

export interface Bounds { south: number; north: number; west: number; east: number }

export interface InertiaLayer {
  src: string;
  /** Lat/lon box of the map image, and of the HiRISE image it is drawn over. */
  map: Bounds;
  image: Bounds;
  scale: [number, number];
  label: string;
  ti_brain: number | null;
  ti_other: number | null;
  ti_far_2_6km: number | null;
}

export interface RockCrop {
  src: string;
  size_m: number;
  image_px: number;
  brain_coral_share: number;
  density_inside_per_km2: number;
  density_outside_per_km2: number;
  rocks_inside: number;
  rocks_outside: number;
}

/** Notes from the surveys about single sites, shown in that image's popup. */
export const SITE_NOTES: Record<string, string> = {
  ESP_061075_2195:
    "Rock survey: the ground on both sides of the mask edge here looks like brain coral, so this site's deficit may partly reflect where the classifier drew its boundary.",
  ESP_035651_2210: "Flagged by the classifier but not checked by people; the vetted-only results leave it out.",
};

export interface SiteLayers {
  id: string;
  grid: [number, number] | null;
  layers: { valid?: EncodedGrid; themis_night?: NightLayer; rocks?: RocksLayer; themis_ti?: InertiaLayer; rock_crop?: RockCrop };
}

/** Where a map with lat/lon box ``map`` sits over an image with box ``image``, in % of the image (equirectangular). */
export function placeBox(map: Bounds, image: Bounds): { left: number; top: number; width: number; height: number } {
  const w = image.east - image.west, h = image.north - image.south;
  if (!(w > 0 && h > 0)) throw new Error("empty image bounds");
  return {
    left: (100 * (map.west - image.west)) / w,
    top: (100 * (image.north - map.north)) / h,
    width: (100 * (map.east - map.west)) / w,
    height: (100 * (map.north - map.south)) / h,
  };
}

export function b64bytes(s: string): Uint8Array {
  const bin = atob(s);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

/** Decode a grid to numbers; missing cells are NaN. Throws if the size does not match. */
export function decodeGrid(g: EncodedGrid, n: number): Float32Array {
  const bytes = b64bytes(g.data);
  let raw: ArrayLike<number>;
  if (g.encoding === "uint8") raw = bytes;
  else if (g.encoding === "int8") raw = new Int8Array(bytes.buffer, bytes.byteOffset, bytes.length);
  else if (g.encoding === "uint16") {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
    raw = Array.from({ length: bytes.length / 2 }, (_, i) => dv.getUint16(2 * i, true));
  } else throw new Error(`unknown encoding ${(g as EncodedGrid).encoding}`);
  if (raw.length !== n) throw new Error(`grid has ${raw.length} cells, expected ${n}`);
  const scale = g.scale ?? 1;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = g.missing !== undefined && raw[i] === g.missing ? NaN : raw[i] * scale;
  return out;
}

type RGB = [number, number, number];
const COLD: RGB = [59, 130, 246];
const MID: RGB = [128, 134, 144];
const WARM: RGB = [239, 104, 52];

const mix = (a: RGB, b: RGB, t: number): RGB => [0, 1, 2].map((k) => Math.round(a[k] + (b[k] - a[k]) * t)) as RGB;

/** Diverging ramp: blue below zero, gray at zero, orange above; clipped at ±limit. */
export function diverging(v: number, limit: number): RGB {
  const t = Math.max(-1, Math.min(1, v / limit));
  return t < 0 ? mix(MID, COLD, -t) : mix(MID, WARM, t);
}

/** Sequential ramp, linear from lo to hi (clipped): dark to bright teal. */
export function sequential(v: number, lo: number, hi: number): RGB {
  const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
  return mix([20, 52, 60], [120, 240, 210], t);
}

/** Is a value outside its null range (and on which side)? */
export function outsideRange(m: Measurement): "below" | "above" | null {
  if (m.inside === null || m.random_lo === null || m.random_hi === null) return null;
  if (m.inside < m.random_lo) return "below";
  if (m.inside > m.random_hi) return "above";
  return null;
}
