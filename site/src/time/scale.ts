/**
 * When the 40°N ice table sat at the depth that cracks the ground into ~20 m polygons: a port of
 * brainterrain.timeline (obliquity_for_ice_depth, polygon_scale), tested against make_story.py's numbers.
 * Crack spacing for a depth is read from Mellon et al. (2008, Fig. 13a), not computed here.
 */

export interface IceRow {
  obliquity: number;
  ice_table_m: number | null;
}

function pts(rows: IceRow[]): [number, number][] {
  return rows.filter((r) => r.ice_table_m).map((r) => [Math.log(r.ice_table_m!), r.obliquity] as [number, number]).sort((a, b) => a[0] - b[0]);
}

function interp(x: number, xs: number[], ys: number[]): number {
  for (let i = 0; i + 1 < xs.length; i++) if (x >= xs[i] && x <= xs[i + 1]) return ys[i] + ((x - xs[i]) * (ys[i + 1] - ys[i])) / (xs[i + 1] - xs[i]);
  return x <= xs[0] ? ys[0] : ys[ys.length - 1];
}

/** Obliquity at which the model's 40°N ice table is depthM deep, interpolated in log depth (null outside the table). */
export function obliquityForIceDepth(rows: IceRow[], depthM: number): number | null {
  const p = pts(rows);
  const x = Math.log(depthM);
  if (!p.length || x < p[0][0] || x > p[p.length - 1][0]) return null;
  return interp(x, p.map((q) => q[0]), p.map((q) => q[1]));
}

/** The model's 40°N ice-table depth at an obliquity (null where no ice is stable). */
export function iceDepthAt(rows: IceRow[], obliquity: number): number | null {
  const p = pts(rows).sort((a, b) => a[1] - b[1]);
  if (!p.length || obliquity < p[0][1]) return null;
  return Math.exp(interp(Math.min(obliquity, p[p.length - 1][1]), p.map((q) => q[1]), p.map((q) => q[0])));
}

export interface PolygonScale {
  obliquityRange: [number, number] | null;
  lastKyr: number | null;
  share: number | null;
}

/** As brainterrain.timeline.polygon_scale: real depths depthM looked up at modelBias times in the model. */
export function polygonScale(rows: IceRow[], t: number[], obl: number[], depthM: [number, number] = [0.1, 0.2], modelBias = 1): PolygonScale {
  let hi = obliquityForIceDepth(rows, depthM[1] * modelBias);
  const lo = obliquityForIceDepth(rows, depthM[0] * modelBias);
  if (hi === null && lo !== null) hi = Math.min(...rows.filter((r) => r.ice_table_m).map((r) => r.obliquity));
  if (hi === null || lo === null) return { obliquityRange: null, lastKyr: null, share: null };
  let last: number | null = null;
  let n = 0;
  obl.forEach((o, i) => {
    if (o >= hi! && o <= lo) {
      n++;
      last = last === null ? t[i] : Math.max(last, t[i]);
    }
  });
  return { obliquityRange: [hi, lo], lastKyr: last, share: n / obl.length };
}

/** What thermal contraction makes over ice at this depth (Mellon et al. 2008). */
export function crackSpacing(depthM: number | null): string {
  if (depthM === null) return "no stable ice at 40°N";
  if (depthM <= 0.06) return "3–6 m polygons";
  if (depthM < 0.1) return "polygons between 5 and 20 m";
  if (depthM <= 0.2) return "about 20 m polygons";
  return "no cracks: ice too deep";
}
