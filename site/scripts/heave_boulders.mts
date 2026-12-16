/**
 * Boulders of the survey's sizes carried through the sorting model, for
 * several thicknesses of the layer that freezes and thaws.
 *
 *   npx tsx site/scripts/heave_boulders.mts        (about a minute)
 *
 * Writes site/public/data/heave/boulder_runs.json: the boulders' ridge ÷
 * trough ratio against iterations, measured as the rock survey measures it.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { boulderRidgeTrough, createBoulders, stepBoulders } from "../src/heave/boulders.ts";
import { surveySummary, type MarsInputs } from "../src/heave/mars.ts";
import { KW2003, boxMean, createState, step } from "../src/heave/model.ts";
import { makeRng } from "../src/heave/rng.ts";
import { DLS_PER_ACTIVE } from "../src/heave/scales.ts";

const here = new URL(".", import.meta.url);
const inputs = JSON.parse(readFileSync(new URL("../public/data/heave/mars_inputs.json", here), "utf8")) as MarsInputs;
const survey = surveySummary(inputs.survey);

const N = 192;
const NET = { ...KW2003, nx: N, ny: N, fill: 0.2, csq: 1, ksq: 3, hMax: 10 };
const LAYERS_M = [1, 2, 3, 4.5, 6.6, 10];
const AT = [0, 5, 10, 20, 50, 100, 200, 400];
/** Survey sizes: rocks from 0.75 m, N(>D) falling as exp(-D / 0.32 m) (median of ten scenes), measured up to 3 m. */
const SIZES_M = { dMin: 0.75, d0: 0.32, dMax: 3 };
const WANTED = 1600; // boulders pooled over seeds for each layer
const COVER = 0.1; // at most this share of the ground under boulders
const MAX_SEEDS = 6;

const layerCells = KW2003.dls / DLS_PER_ACTIVE;
const runs = LAYERS_M.map((layerM) => {
  const cellM = layerM / layerCells;
  const meanArea = Math.PI * ((SIZES_M.dMin + SIZES_M.d0) / cellM / 2) ** 2;
  const count = Math.max(4, Math.min(400, Math.floor((COVER * N * N) / meanArea)));
  const seeds = Math.min(MAX_SEEDS, Math.ceil(WANTED / count));
  const ridge = AT.map(() => 0);
  const trough = AT.map(() => 0);
  for (let seed = 1; seed <= seeds; seed++) {
    const state = createState({ ...NET, seed });
    const b = createBoulders(state, { count, dMin: SIZES_M.dMin / cellM, d0: SIZES_M.d0 / cellM, dMax: SIZES_M.dMax / cellM, layer: layerCells }, makeRng(1000 + seed));
    const z = new Float32Array(N * N);
    const tmp = new Float32Array(N * N);
    AT.forEach((at, i) => {
      while (state.cycle < at) {
        step(state);
        stepBoulders(b, state);
      }
      if (at === 0) return; // no relief yet
      boxMean(state.count, N, N, 2, tmp, z);
      const got = boulderRidgeTrough(b, z, N, N, survey.tailShare);
      ridge[i] += got.ridge;
      trough[i] += got.trough;
    });
  }
  const ratio = AT.map((at, i) => (at === 0 ? 1 : trough[i] === 0 ? null : Number((ridge[i] / trough[i]).toFixed(2))));
  console.log(`layer ${layerM} m, cell ${cellM.toFixed(2)} m, ${count} boulders x ${seeds} seeds:`, ratio.join("  "));
  return { layer_m: layerM, cell_m: Number(cellM.toFixed(3)), boulders: count * seeds, ratio, ridge, trough };
});

const out = {
  note: "Polygon-net preset (20% stones, confined). Boulders 0.75 to 3 m, mobility min(1, layer / diameter), contacts on.",
  iterations: AT,
  tail_share: survey.tailShare,
  survey_ridge_trough: { brain_coral: survey.ridgeTroughBrainCoral, outside: survey.ridgeTroughOutside },
  runs,
};
writeFileSync(new URL("../public/data/heave/boulder_runs.json", here), JSON.stringify(out));
