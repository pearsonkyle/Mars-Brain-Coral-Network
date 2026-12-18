/**
 * What a process does to the number of rocks of each size.
 *
 * A spectrum is held as its cumulative count, N(>D): rocks per unit area larger than diameter D (metres).
 * Each process returns a new cumulative count, so processes chain. A detection rate that depends on size
 * alone cancels in a ratio taken bin by bin, so none is modelled here.
 */

/** Rocks per unit area larger than a diameter in metres. */
export type Cumulative = (d: number) => number;

function unit(name: string, v: number): void {
  if (!(v >= 0 && v <= 1)) throw new Error(`${name} must be between 0 and 1, got ${v}`);
}

/** N(>D) = n0 exp(-D / d0): the survey's tail. */
export function exponential(n0: number, d0: number): Cumulative {
  if (!(n0 > 0) || !(d0 > 0)) throw new Error(`count and scale must be positive, got ${n0} and ${d0}`);
  return (d) => n0 * Math.exp(-d / d0);
}

/** A share `keep` of the rocks of every size: ground that was given fewer rocks, or lost them alike. */
export function thinned(n: Cumulative, keep: number): Cumulative {
  unit("share kept", keep);
  return (d) => keep * n(d);
}

/** Every rock keeps a share `factor` of its diameter (spalling, abrasion). */
export function shrunk(n: Cumulative, factor: number): Cumulative {
  if (!(factor > 0 && factor <= 1)) throw new Error(`size factor must be above 0 and at most 1, got ${factor}`);
  return (d) => n(d / factor);
}

/** A share `split` of the rocks breaks into `pieces` equal parts of the same total volume (frost cracking). */
export function fragmented(n: Cumulative, split: number, pieces: number): Cumulative {
  unit("share split", split);
  if (!(pieces >= 2)) throw new Error(`a rock splits into 2 pieces or more, got ${pieces}`);
  const grow = Math.cbrt(pieces);
  return (d) => (1 - split) * n(d) + split * pieces * n(d * grow);
}

/** A cover of thickness `cover` hides rocks whose height, `aspect` × diameter, is below it. */
export function covered(n: Cumulative, cover: number, aspect: number): Cumulative {
  if (!(cover >= 0) || !(aspect > 0)) throw new Error(`cover must not be negative and aspect positive, got ${cover} and ${aspect}`);
  return (d) => n(Math.max(d, cover / aspect));
}

/** Shadow height of a rock under a cover, as a share of its height without one. */
export function shadowUnderCover(d: number, cover: number, aspect: number): number {
  return Math.max(0, 1 - cover / (aspect * d));
}

/** Rocks after ÷ rocks before in each size bin. */
export function binRatios(before: Cumulative, after: Cumulative, edges: number[]): number[] {
  return edges.slice(1).map((hi, k) => (after(edges[k]) - after(hi)) / (before(edges[k]) - before(hi)));
}

/** The e-folding diameter of a measured spectrum (density per bin) above `fromM`, by least squares on its logarithm. */
export function fitTail(edges: number[], density: (number | null)[], fromM: number): number {
  const xs: number[] = [];
  const ys: number[] = [];
  density.forEach((v, k) => {
    if (v !== null && v > 0 && edges[k] >= fromM) {
      xs.push(0.5 * (edges[k] + edges[k + 1]));
      ys.push(Math.log(v / (edges[k + 1] - edges[k])));
    }
  });
  if (xs.length < 3) throw new Error(`the tail needs 3 filled bins or more above ${fromM} m, got ${xs.length}`);
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
  const my = ys.reduce((a, b) => a + b, 0) / ys.length;
  const slope = xs.reduce((s, x, k) => s + (x - mx) * (ys[k] - my), 0) / xs.reduce((s, x) => s + (x - mx) ** 2, 0);
  if (!(slope < 0)) throw new Error("the spectrum does not fall with size");
  return -1 / slope;
}

export interface ProcessFit {
  params: number[];
  rms: number;
  ratios: number[];
}

/** The grid point whose ratios lie closest (root mean square) to the target. */
export function fitProcess(model: (params: number[]) => number[], target: number[], grids: number[][]): ProcessFit {
  let best: ProcessFit | null = null;
  const walk = (at: number[]): void => {
    if (at.length < grids.length) return grids[at.length].forEach((v) => walk([...at, v]));
    const ratios = model(at);
    const rms = Math.sqrt(ratios.reduce((s, r, k) => s + (r - target[k]) ** 2, 0) / target.length);
    if (!best || rms < best.rms) best = { params: at, rms, ratios };
  };
  walk([]);
  if (!best) throw new Error("no grid to search");
  return best;
}
