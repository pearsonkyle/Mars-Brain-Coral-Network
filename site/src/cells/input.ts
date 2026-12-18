/** Reading what a visitor gives the Cell size page: an image's grey levels, a grid of heights, a pixel scale. */

export interface Grid {
  /** Row-major values, rows running south. */
  values: Float64Array;
  width: number;
  height: number;
}

export const PIXEL_RANGE: [number, number] = [0.05, 20];
export const WINDOW_SIZES = [128, 256, 512] as const;

/** A pixel scale in metres, or an error message. */
export function parsePixel(text: string): number | string {
  const v = Number(text);
  if (!Number.isFinite(v)) return "Pixel scale must be a number of metres.";
  if (v < PIXEL_RANGE[0] || v > PIXEL_RANGE[1]) return `Pixel scale must lie between ${PIXEL_RANGE[0]} and ${PIXEL_RANGE[1]} m.`;
  return v;
}

/** Grey levels of RGBA pixels (Rec. 601 weights, as PIL's "L"). */
export function greyFromRgba(rgba: ArrayLike<number>, width: number, height: number): Grid {
  const values = new Float64Array(width * height);
  for (let i = 0; i < values.length; i++) {
    values[i] = (rgba[4 * i] * 299 + rgba[4 * i + 1] * 587 + rgba[4 * i + 2] * 114) / 1000;
  }
  return { values, width, height };
}

/** Heights in metres from text: one row per line, separated by commas, tabs, semicolons or spaces. */
export function parseHeightGrid(text: string, noData?: number): Grid | string {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !l.startsWith("#"));
  if (lines.length < 64) return `Need at least 64 rows of heights, found ${lines.length}.`;
  if (lines.length > 4096) return "At most 4096 rows of heights.";
  const rows = lines.map((l) => l.split(/[\s,;]+/).map(Number));
  const width = rows[0].length;
  if (width < 64) return `Need at least 64 heights per row, found ${width}.`;
  const values = new Float64Array(width * rows.length);
  for (let r = 0; r < rows.length; r++) {
    if (rows[r].length !== width) return `Row ${r + 1} holds ${rows[r].length} values, the first holds ${width}.`;
    for (let c = 0; c < width; c++) {
      const v = rows[r][c];
      if (!Number.isFinite(v) || (noData !== undefined && v === noData)) return `Row ${r + 1}, column ${c + 1} is not a height (crop to ground without gaps).`;
      values[r * width + c] = v;
    }
  }
  return { values, width, height: rows.length };
}

/** Heights stored as little-endian int16 millimetres (the page's DTM examples). */
export function gridFromInt16mm(buf: ArrayBuffer, n: number): Grid {
  const v = new Int16Array(buf);
  if (v.length !== n * n) throw new Error(`expected ${n * n} heights, got ${v.length}`);
  return { values: Float64Array.from(v, (x) => x / 1000), width: n, height: n };
}

/** Largest window size the grid can hold, or 0 when it is smaller than every size. */
export function largestWindow(g: Grid): number {
  return [...WINDOW_SIZES].reverse().find((s) => s <= g.width && s <= g.height) ?? 0;
}

/** Square window of side n centred as near (cx, cy) as the grid allows; returns the values and its corner. */
export function cropWindow(g: Grid, n: number, cx: number, cy: number): { values: Float64Array; x0: number; y0: number } {
  if (n > g.width || n > g.height) throw new Error(`window of ${n} px does not fit a ${g.width} x ${g.height} grid`);
  const x0 = Math.min(Math.max(0, Math.round(cx - n / 2)), g.width - n);
  const y0 = Math.min(Math.max(0, Math.round(cy - n / 2)), g.height - n);
  const values = new Float64Array(n * n);
  for (let r = 0; r < n; r++) values.set(g.values.subarray((y0 + r) * g.width + x0, (y0 + r) * g.width + x0 + n), r * n);
  return { values, x0, y0 };
}
