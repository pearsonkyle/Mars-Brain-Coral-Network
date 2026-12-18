/**
 * Three runs behind the numbers in the README:
 *
 *  1. fit: boulders' density by terrain height share against each surveyed scene;
 *  2. edge: ground that freezes and thaws beside ground that does not;
 *  3. crater: a bowl whose slope grows towards the wall.
 *
 *   npx tsx site/scripts/heave_scenes.mts        (about three minutes)
 *
 * Writes site/public/data/heave/scene_runs.json.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { createBoulders, stepBoulders, type Boulders } from "../src/heave/boulders.ts";
import type { MarsInputs } from "../src/heave/mars.ts";
import { measure } from "../src/heave/metrics.ts";
import { KW2003, boxMean, createState, step, type HeaveState } from "../src/heave/model.ts";
import { RELIEF_PER_LAYER, armour, diffuse, reliefStats, sortedRelief, sublimate } from "../src/heave/relief.ts";
import { makeRng } from "../src/heave/rng.ts";
import { columnProfile, craterFloor, craterRings, edgeActivity } from "../src/heave/scenes.ts";

const here = new URL(".", import.meta.url);
const inputs = JSON.parse(readFileSync(new URL("../public/data/heave/mars_inputs.json", here), "utf8")) as MarsInputs;
const LAYER_M = 6.6;
const CELL_M = LAYER_M / 10;
const NET = { ...KW2003, fill: 0.2, csq: 1, ksq: 3, hMax: 10 };
const ROCKS = { dMin: 0.75 / CELL_M, d0: 0.32 / CELL_M, dMax: 3 / CELL_M, layer: 10 };
const round = (v: number, d = 3) => Number(v.toFixed(d));

/** Boulders per equal share of the terrain from lowest to highest, relative to the mean. */
function byElevation(b: Boulders, z: Float32Array, nx: number, parts: number, mask?: (c: number) => boolean): number[] {
  const cells = Array.from(z.keys()).filter((c) => !mask || mask(c));
  cells.sort((p, q) => z[p] - z[q]);
  const rank = new Int32Array(z.length).fill(-1);
  cells.forEach((c, r) => (rank[c] = Math.min(parts - 1, Math.floor((r / cells.length) * parts))));
  const got = new Array<number>(parts).fill(0);
  let n = 0;
  for (let k = 0; k < b.x.length; k++) {
    const r = rank[Math.floor(b.y[k]) * nx + Math.floor(b.x[k])];
    if (r >= 0) {
      got[r]++;
      n++;
    }
  }
  return got.map((g) => (n ? (g * parts) / n : 0));
}

// 1. Fit -------------------------------------------------------------------
const N = 192;
const SEEDS = 8;
const ITER = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30, 50];
const curves = ITER.map(() => new Array<number>(10).fill(0));
for (let seed = 1; seed <= SEEDS; seed++) {
  const state = createState({ ...NET, nx: N, ny: N, seed });
  const b = createBoulders(state, { count: 400, ...ROCKS }, makeRng(500 + seed));
  const z = new Float32Array(N * N);
  ITER.forEach((at, i) => {
    while (state.cycle < at) {
      step(state);
      stepBoulders(b, state);
    }
    // Before any sorting there is no relief to rank: a flat curve.
    if (at === 0) return curves[i].forEach((_, k) => (curves[i][k] += 1 / SEEDS));
    boxMean(state.count, N, N, 2, new Float32Array(N * N), z);
    byElevation(b, z, N, 10).forEach((v, k) => (curves[i][k] += v / SEEDS));
  });
}
const rms = (a: number[], b: number[]) => Math.sqrt(a.reduce((s, v, k) => s + (v - b[k]) ** 2, 0) / a.length);
const fit = inputs.survey.map((scene) => {
  const one = (obs: number[]) => {
    const errs = curves.map((c) => rms(c, obs));
    const best = errs.indexOf(Math.min(...errs));
    return { iterations: ITER[best], rms: round(errs[best]), rms_unsorted: round(errs[0]) };
  };
  return { scene: scene.scene, brain_coral: one(scene.brain_coral_by_elevation), outside: one(scene.outside_by_elevation) };
});
console.log("model curves:");
ITER.forEach((at, i) => console.log(String(at).padStart(3), curves[i].map((v) => v.toFixed(2)).join(" ")));
for (const f of fit) console.log(f.scene, "brain coral", JSON.stringify(f.brain_coral), "outside", JSON.stringify(f.outside));

// 1b. Sizes ----------------------------------------------------------------
// Share of boulders on the higher half of the ground after 10 iterations, by diameter, for the survey's
// size classes. `grip` is the depth that moves a rock (mobility = min(1, grip / diameter)).
const SIZE_EDGES_M = [0.75, 1.0, 1.25, 1.5, 2.0, 4.0];
function highsBySize(gripM: number, seeds: number): { share: number[]; rocks: number[] } {
  const high = new Array<number>(SIZE_EDGES_M.length - 1).fill(0);
  const all = new Array<number>(SIZE_EDGES_M.length - 1).fill(0);
  for (let seed = 1; seed <= seeds; seed++) {
    const state = createState({ ...NET, nx: N, ny: N, seed: 100 + seed });
    const b = createBoulders(state, { count: 600, ...ROCKS, layer: gripM / CELL_M }, makeRng(900 + seed));
    for (let i = 0; i < 10; i++) {
      step(state);
      stepBoulders(b, state);
    }
    const z = boxMean(state.count, N, N, 2, new Float32Array(N * N), new Float32Array(N * N));
    const mid = Float32Array.from(z).sort()[z.length >> 1];
    for (let k = 0; k < b.x.length; k++) {
      const bin = SIZE_EDGES_M.findIndex((e, i) => i > 0 && b.d[k] * CELL_M < e) - 1;
      if (bin < 0) continue;
      all[bin]++;
      if (z[Math.floor(b.y[k]) * N + Math.floor(b.x[k])] > mid) high[bin]++;
    }
  }
  return { share: high.map((h, i) => round(h / Math.max(1, all[i]))), rocks: all };
}
const sizes = { size_edges_m: SIZE_EDGES_M, iterations: 10, grip_6_6_m: highsBySize(LAYER_M, 30), grip_1_5_m: highsBySize(1.5, 30) };
console.log("sizes", JSON.stringify(sizes));

// 2. Edge ------------------------------------------------------------------
const EX = 256;
const EY = 128;
const edgeState = createState({ ...NET, nx: EX, ny: EY, seed: 3 });
edgeState.activity = edgeActivity(EX, EY, EX / 2, 8);
const edgeRocks = createBoulders(edgeState, { count: 600, ...ROCKS }, makeRng(77));
const side = (active: boolean) => (c: number) => (active ? c % EX > 16 && c % EX < 112 : c % EX > 144 && c % EX < 240);
/** Share of the boulders on the higher half of one side's ground, on the sorted relief smoothed over 5 cells. */
const onHighs = (active: boolean): number => {
  const z = sortedRelief(edgeState.count, EX, EY, NET.hMax, RELIEF_PER_LAYER * LAYER_M);
  const smooth = boxMean(z, EX, EY, 2, new Float32Array(EX * EY), new Float32Array(EX * EY));
  return round(byElevation(edgeRocks, smooth, EX, 2, side(active))[1] / 2, 3);
};
const EARLY = 10;
let early = { active: 0, inactive: 0 };
for (let i = 0; i < 300; i++) {
  step(edgeState);
  stepBoulders(edgeRocks, edgeState);
  if (i + 1 === EARLY) early = { active: onHighs(true), inactive: onHighs(false) };
}
const late = { active: onHighs(true), inactive: onHighs(false) };
const BIN = 16;
const rockCells = new Float32Array(EX * EY);
for (let k = 0; k < edgeRocks.x.length; k++) rockCells[Math.floor(edgeRocks.y[k]) * EX + Math.floor(edgeRocks.x[k])]++;
const visible = Float32Array.from(edgeState.count, (v) => (v > 0 ? 1 : 0));
const cover = armour(edgeState.count, EX, EY, NET.hMax);
const zEdge = sortedRelief(edgeState.count, EX, EY, NET.hMax, RELIEF_PER_LAYER * LAYER_M);
// Ice is lost only where the ground holds it: the active side.
const loss = 3;
for (let c = 0; c < zEdge.length; c++) zEdge[c] -= loss * edgeState.activity[c] * (1 - cover[c]);
diffuse(zEdge, EX, EY, 2 / CELL_M);
const zSmooth = boxMean(zEdge, EX, EY, 2, new Float32Array(EX * EY), new Float32Array(EX * EY));
const half = (v: number[], active: boolean) => {
  const part = active ? v.slice(1, v.length / 2 - 1) : v.slice(v.length / 2 + 1, -1);
  return part.reduce((a, b) => a + b, 0) / part.length;
};
const prof = {
  boulders: columnProfile(rockCells, EX, EY, BIN),
  visible: columnProfile(visible, EX, EY, BIN),
  height: columnProfile(zEdge, EX, EY, BIN),
};
const tops = (active: boolean) => byElevation(edgeRocks, zSmooth, EX, 10, side(active));
const edge = {
  note: `Left half freezes and thaws, right half does not; 8-cell ramp; ${loss} m of ice lost on the left where stones do not cover it; 2 m wind smoothing.`,
  bin_m: round(BIN * CELL_M, 1),
  boulders_per_bin: prof.boulders.map((v) => round(v * BIN * EY, 0)),
  boulder_density_active_over_inactive: round(half(prof.boulders, true) / half(prof.boulders, false), 2),
  stones_in_view_active_over_inactive: round(half(prof.visible, true) / half(prof.visible, false), 2),
  height_step_m: round(half(prof.height, true) - half(prof.height, false), 2),
  boulders_top_tenth_active: round(tops(true)[9], 2),
  boulders_top_tenth_inactive: round(tops(false)[9], 2),
  share_on_highs: { early_iterations: EARLY, early, late_iterations: 300, late },
};
console.log("edge", JSON.stringify(edge));

// 3. Crater ----------------------------------------------------------------
const C = 256;
const crater = [3, 5, 10, 20].map((rimDeg) => {
  const bowl = craterFloor(C, C, rimDeg);
  const s: HeaveState = createState({ ...NET, nx: C, ny: C, seed: 5 });
  s.slopeField = bowl.slope;
  s.activity = bowl.activity;
  for (let i = 0; i < 300; i++) step(s);
  const rings = craterRings(s, bowl, rimDeg, 4).map((r) => ({ from: r.from, to: r.to, slope_deg: round(r.slopeDeg, 1), radialness: round(r.radialness, 2) }));
  console.log("crater rim", rimDeg, rings.map((r) => `${r.slope_deg}°:${r.radialness}`).join("  "));
  return { rim_deg: rimDeg, radius_m: round(bowl.radius * CELL_M, 0), rings };
});

// Relief of the plain net under sublimation and wind -------------------------
const flat = createState({ ...NET, nx: N, ny: N, seed: 1 });
for (let i = 0; i < 300; i++) step(flat);
const flatCover = armour(flat.count, N, N, NET.hMax);
const relief = [
  { ice_lost_m: 0, wind_m: 0 },
  { ice_lost_m: 0, wind_m: 2 },
  { ice_lost_m: 3, wind_m: 0 },
  { ice_lost_m: 3, wind_m: 2 },
  { ice_lost_m: 3, wind_m: 4 },
].map((c) => {
  const z = sortedRelief(flat.count, N, N, NET.hMax, RELIEF_PER_LAYER * LAYER_M);
  sublimate(z, flatCover, c.ice_lost_m);
  diffuse(z, N, N, c.wind_m / CELL_M);
  const st = reliefStats(z, N, N, CELL_M);
  return { ...c, range_m: round(st.range, 2), steepest_deg: round(st.maxSlopeDeg, 0) };
});
console.log("relief", JSON.stringify(relief), "pattern", measure(flat).pattern);

writeFileSync(
  new URL("../public/data/heave/scene_runs.json", here),
  JSON.stringify({ layer_m: LAYER_M, cell_m: CELL_M, fit: { iterations: ITER, model_by_elevation: curves.map((c) => c.map((v) => round(v))), scenes: fit }, sizes, edge, crater, relief }),
);
