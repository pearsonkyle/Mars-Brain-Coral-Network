/**
 * The sorting model reduced to numbers that can be measured from orbit.
 *
 *   npx tsx site/scripts/heave_observables.mts --fields /tmp/heave_fields
 *
 * Sweeps stone share, confinement of the squeezed stones, slope and run length, and writes for every
 * case and stage the pattern's numbers in units of the freezing layer's thickness (the model has no
 * other length). With --fields it also writes each stone-depth field as raw uint8 with a manifest, so
 *   python site/scripts/heave_wavelength.py --fields /tmp/heave_fields --cellsize <repo with cellsize/>
 * can measure the wavelength with the estimator used on the HiRISE images and write
 * site/public/data/heave/observables.json. Without that step this script's own numbers are printed only.
 *
 * Lengths: the layer is 10 cells (D_ls = 5 cells = half the layer, scales.ts).
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { measure } from "../src/heave/metrics.ts";
import { KW2003, createState, step, type HeaveParams } from "../src/heave/model.ts";
import { DLS_PER_ACTIVE } from "../src/heave/scales.ts";

const GRID = 256;
const STAGES = [3, 10, 30, 100, 300, 600];
const SEEDS = [1, 2];
const LAYER_CELLS = KW2003.dls / DLS_PER_ACTIVE;
const args = process.argv.slice(2);
const at = args.indexOf("--fields");
const fieldsDir = at >= 0 ? args[at + 1] : null;
if (at >= 0 && !fieldsDir) throw new Error("--fields needs a folder");
if (fieldsDir) mkdirSync(fieldsDir, { recursive: true });

interface Case {
  id: string;
  fill: number;
  confined: boolean;
  slopeDeg: number;
}
const cases: Case[] = [];
for (const confined of [false, true]) for (const fill of [0.1, 0.2, 0.3, 0.4, 0.5]) cases.push({ id: `${confined ? "net" : "free"}-f${fill * 100}`, fill, confined, slopeDeg: 0 });
for (const slopeDeg of [2, 5, 10, 20]) cases.push({ id: `net-f20-s${slopeDeg}`, fill: 0.2, confined: true, slopeDeg });

const round = (v: number, d = 3) => (Number.isFinite(v) ? Number(v.toFixed(d)) : null);
const rows: Record<string, unknown>[] = [];
for (const c of cases) {
  for (const seed of SEEDS) {
    const params: HeaveParams = {
      ...KW2003,
      nx: GRID,
      ny: GRID,
      fill: c.fill,
      seed,
      slopeX: Math.tan((c.slopeDeg * Math.PI) / 180),
      slopeY: 0,
      ...(c.confined ? { csq: 1, ksq: 3, hMax: 10 } : {}),
    };
    const state = createState(params);
    for (const stage of STAGES) {
      while (state.cycle < stage) step(state);
      const m = measure(state);
      const file = `${c.id}-seed${seed}-it${stage}.u8`;
      if (fieldsDir) writeFileSync(join(fieldsDir, file), Uint8Array.from(state.count, (v) => Math.min(255, v)));
      rows.push({
        case: c.id,
        fill: c.fill,
        confined: c.confined,
        slope_deg: c.slopeDeg,
        seed,
        iterations: stage,
        file,
        pattern: m.pattern,
        stone_area: round(m.stoneArea),
        sorted: round(m.sorted),
        connectivity: round(m.connectivity),
        anisotropy: round(m.anisotropy),
        transect_spacing_over_layer: round(m.spacing / LAYER_CELLS),
      });
    }
    console.log(c.id, seed, JSON.stringify(rows[rows.length - 1]));
  }
}
if (fieldsDir) writeFileSync(join(fieldsDir, "manifest.json"), JSON.stringify({ grid: GRID, layer_cells: LAYER_CELLS, h_max: { free: KW2003.hMax, net: 10 }, stages: STAGES, rows }));
