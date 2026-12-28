/**
 * Can the frost heave model make the survey's rock deficit inside brain coral?
 *
 *   npx tsx site/scripts/heave_deficit.mts
 *
 * Reads public/data/heave/rock_classifier.json (site/scripts/rock_classifier.py) and writes
 * public/data/heave/deficit_runs.json:
 *  1. target: inside ÷ outside rock density in seven size bins, the median over scenes, divided by the
 *     detector's recovery of planted rocks inside against outside where the survey measured it;
 *  2. the simulation as built: rocks are conserved, so the only loss is rocks that sorting pushes so
 *     close together that their shadows would be counted as one (measured in the boulder run);
 *  3. one- and two-number processes acting on the survey's size spectrum (src/heave/deficit.ts), each
 *     fitted to the target, with the shadow height each predicts.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { createBoulders, stepBoulders, type Boulders } from "../src/heave/boulders.ts";
import { binRatios, covered, exponential, fitProcess, fitTail, fragmented, shadowUnderCover, shrunk, thinned, type Cumulative } from "../src/heave/deficit.ts";
import { median } from "../src/heave/mars.ts";
import { KW2003, createState, step } from "../src/heave/model.ts";
import { makeRng } from "../src/heave/rng.ts";

interface Classifier {
  spectrum_edges_m: number[];
  spectrum: { outside: number[] };
  summary: { height_ratio_median: number };
  scenes: Record<string, { spectrum: { inside: number[]; outside: number[] }; height_over_diameter: { outside: number }; recovery_ratio?: { sizes_m: number[]; inside_over_outside: number[] } }>;
}
const here = new URL(".", import.meta.url);
const data = JSON.parse(readFileSync(new URL("../public/data/heave/rock_classifier.json", here), "utf8")) as Classifier;
const round = (v: number, d = 3) => Number(v.toFixed(d));

// 1. Target ----------------------------------------------------------------
const EDGES = [0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 4];
/** Sizes from which the catalogue's counts fall steadily with size (its mode is at 1.25 to 1.4 m). */
const COMPLETE_M = 1.5;
const fine = data.spectrum_edges_m;
const rebin = (v: number[]) => EDGES.slice(1).map((hi, k) => v.reduce((s, x, i) => (fine[i] >= EDGES[k] && fine[i] < hi ? s + x : s), 0));
/** Linear interpolation, held flat beyond the ends. */
const interp = (x: number, xs: number[], ys: number[]): number => {
  if (x <= xs[0]) return ys[0];
  for (let k = 1; k < xs.length; k++) if (x <= xs[k]) return ys[k - 1] + ((ys[k] - ys[k - 1]) * (x - xs[k - 1])) / (xs[k] - xs[k - 1]);
  return ys[ys.length - 1];
};
const withRecovery = Object.values(data.scenes).filter((s) => s.recovery_ratio);
/** Measured ratios, and the same divided by the share of planted rocks the detector finds inside against outside. */
const ratiosOf = (s: Classifier["scenes"][string], correct: boolean): number[] => {
  const a = rebin(s.spectrum.inside);
  const b = rebin(s.spectrum.outside);
  return a.map((x, k) => {
    const rec = correct && s.recovery_ratio ? interp(0.5 * (EDGES[k] + EDGES[k + 1]), s.recovery_ratio.sizes_m, s.recovery_ratio.inside_over_outside) : 1;
    return x / b[k] / rec;
  });
};
const corrected = withRecovery.length > 0;
const rawTarget = EDGES.slice(1).map((_, k) => round(median(Object.values(data.scenes).map((s) => ratiosOf(s, false)[k]))));
const perScene = (corrected ? withRecovery : Object.values(data.scenes)).map((s) => ratiosOf(s, corrected));
const target = EDGES.slice(1).map((_, k) => round(median(perScene.map((r) => r[k]))));
const first = EDGES.indexOf(COMPLETE_M);
const falling = perScene.filter((r) => r[r.length - 1] < 0.8 * r[first]).length;
const d0 = fitTail(fine, data.spectrum.outside, COMPLETE_M);
const aspect = median(Object.values(data.scenes).map((s) => s.height_over_diameter.outside));
const N = exponential(1, d0);
console.log("target", target, "d0", d0.toFixed(3), "aspect", aspect.toFixed(2), "scenes falling above", COMPLETE_M, falling);

// 2. The simulation as built ------------------------------------------------
const NET = { ...KW2003, fill: 0.2, csq: 1, ksq: 3, hMax: 10 };
const GRID = 192;
const CELL_M = 0.66;
const ROCKS = { count: 209, dMin: 0.75 / CELL_M, d0: 0.32 / CELL_M, dMax: 3 / CELL_M, layer: 10 };
const BINS = [0.75, 1, 1.5, 3];
/** Boulders left when a rock within 1.5 × the two radii of a larger one is counted with it, by size. */
function counted(b: Boulders): number[] {
  const out = new Array<number>(BINS.length - 1).fill(0);
  for (let i = 0; i < b.x.length; i++) {
    let alone = true;
    for (let j = 0; j < b.x.length && alone; j++) {
      if (j === i || b.d[j] < b.d[i] || (b.d[j] === b.d[i] && j > i)) continue;
      let dx = Math.abs(b.x[i] - b.x[j]);
      let dy = Math.abs(b.y[i] - b.y[j]);
      dx = Math.min(dx, GRID - dx);
      dy = Math.min(dy, GRID - dy);
      if (Math.hypot(dx, dy) < 0.75 * (b.d[i] + b.d[j])) alone = false;
    }
    const bin = BINS.findIndex((e, k) => k > 0 && b.d[i] * CELL_M < e) - 1;
    if (alone && bin >= 0) out[bin]++;
  }
  return out;
}
const STAGES = [0, 10, 50, 300];
const SEEDS = 12;
const kept = STAGES.map(() => new Array<number>(BINS.length - 1).fill(0));
for (let seed = 1; seed <= SEEDS; seed++) {
  const state = createState({ ...NET, nx: GRID, ny: GRID, seed: 40 + seed });
  const b = createBoulders(state, ROCKS, makeRng(700 + seed));
  STAGES.forEach((at, s) => {
    while (state.cycle < at) {
      step(state);
      stepBoulders(b, state);
    }
    counted(b).forEach((v, k) => (kept[s][k] += v));
  });
}
const merging = STAGES.map((at, s) => ({ iterations: at, counted_over_unsorted: kept[s].map((v, k) => round(v / kept[0][k])) }));
console.log("merging", JSON.stringify(merging));

// 3. Processes on the size spectrum -------------------------------------------
const steps = (lo: number, hi: number, n: number) => Array.from({ length: n + 1 }, (_, k) => round(lo + ((hi - lo) * k) / n, 4));
const KEEP = steps(0.2, 1, 80);
const SHARE = steps(0, 1, 100);
const FACTOR = steps(0.5, 1, 100);
const COVER = steps(0, 2, 100);
const ratios = (after: Cumulative) => binRatios(N, after, EDGES);
/** Mean shadow height of the rocks still seen above the completeness limit, as a share of the uncovered height. */
const shadow = (cover: number): number => {
  let sum = 0;
  let n = 0;
  for (let d = COMPLETE_M; d < 4; d += 0.01) {
    const w = Math.exp(-d / d0);
    const s = shadowUnderCover(d, cover, aspect);
    if (s > 0) {
      sum += w * s;
      n += w;
    }
  }
  return n ? sum / n : 0;
};
const CASES: { name: string; numbers: string[]; grids: number[][]; model: (p: number[]) => Cumulative; shadow?: (p: number[]) => number }[] = [
  { name: "Sorting only (the simulation as built)", numbers: [], grids: [], model: () => N },
  { name: "Fewer rocks of every size", numbers: ["share kept"], grids: [KEEP], model: (p) => thinned(N, p[0]) },
  { name: "A cover that hides low rocks", numbers: ["cover (m)"], grids: [COVER], model: (p) => covered(N, p[0], aspect), shadow: (p) => shadow(p[0]) },
  { name: "Every rock shrinks", numbers: ["diameter kept"], grids: [FACTOR], model: (p) => shrunk(N, p[0]) },
  { name: "Frost cracking: rocks split in two", numbers: ["share split"], grids: [SHARE], model: (p) => fragmented(N, p[0], 2) },
  { name: "Fewer rocks, and frost cracking", numbers: ["share kept", "share split"], grids: [KEEP, SHARE], model: (p) => thinned(fragmented(N, p[1], 2), p[0]) },
  { name: "Fewer rocks, and every rock shrinks", numbers: ["share kept", "diameter kept"], grids: [KEEP, FACTOR], model: (p) => thinned(shrunk(N, p[1]), p[0]) },
  { name: "Fewer rocks, and a cover", numbers: ["share kept", "cover (m)"], grids: [KEEP, COVER], model: (p) => thinned(covered(N, p[1], aspect), p[0]), shadow: (p) => shadow(p[1]) },
];
const rmsOver = (r: number[], from: number) => Math.sqrt(r.slice(from).reduce((s, v, k) => s + (v - target[from + k]) ** 2, 0) / (r.length - from));
const processes = CASES.map((c) => {
  const fit = fitProcess((p) => ratios(c.model(p)), target, c.grids);
  const out = {
    name: c.name,
    numbers: Object.fromEntries(c.numbers.map((n, k) => [n, fit.params[k]])),
    ratios: fit.ratios.map((v) => round(v)),
    rms: round(fit.rms),
    rms_complete: round(rmsOver(fit.ratios, first)),
    shadow_ratio: round(c.shadow ? c.shadow(fit.params) : 1),
  };
  console.log(out.name.padEnd(40), JSON.stringify(out.numbers), out.ratios.join(" "), "rms", out.rms, out.rms_complete, "shadow", out.shadow_ratio);
  return out;
});

writeFileSync(
  new URL("../public/data/heave/deficit_runs.json", here),
  JSON.stringify({
    note: "Inside ÷ outside rock density by size: the survey's median scene against processes acting on the survey's size spectrum.",
    edges_m: EDGES,
    complete_from_m: COMPLETE_M,
    target,
    target_uncorrected: rawTarget,
    corrected_for_recovery: corrected,
    scenes: perScene.length,
    scenes_falling_above_complete: falling,
    d0_m: round(d0),
    aspect: round(aspect),
    shadow_ratio_survey: data.summary.height_ratio_median,
    merging,
    processes,
  }),
);
