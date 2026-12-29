/** The assistant's tools: plain functions over the site's published data, so every number it gives can be traced. */
import { DEFAULTS, type Env, estimate, type Options, tierOf, type Unvetted } from "../estimate/rates";
import { pdsPaths } from "../hirise";
import { type Results, STATUS } from "../map/data";
import { REFERENCES, VALIDATION } from "../story/content";
import type { Story } from "../story/data";
import type { Tools } from "./agent";

/** composition.json (story/make_composition.py): CRISM and OMEGA at the vetted images. */
export interface Composition {
  what: string;
  crism: { summary_by_vetting: unknown[]; registration: unknown; archive_check_max: number; images: Record<string, unknown> };
  references: unknown;
  omega: unknown;
  mms?: unknown;
  cassis?: unknown;
  compare?: unknown;
  survey?: unknown;
}

export interface Context {
  results: Results;
  env: Env;
  story: Story;
  composition?: Composition;
}

const fn = (name: string, description: string, properties: Record<string, unknown> = {}) => ({
  type: "function" as const,
  function: { name, description, parameters: { type: "object", properties } },
});

export const TOOL_SPECS = [
  fn("story_numbers", "Every number on the Story page (story.json). No path: the top-level keys. With a dotted path such as latitude.observed_band.N or polygon_scale: that value.", {
    path: { type: "string" },
  }),
  fn("estimate_rates", "Recompute the brain coral rate by latitude under other choices (the Your own estimate page). Returns the half-maximum bands, 30–50° rates, tier precision and calibration.", {
    maybe_weight: { type: "number", description: "0 to 1, default 0.5" },
    unvetted: { type: "string", enum: ["tier", "hemisphere", "zero"] },
    bin_deg: { type: "number", description: "1 to 10" },
    ci15_min: { type: "number", description: "SWIM 1–5 m ice consistency at least (−1 to 1)" },
    slope_max: { type: "number", description: "MOLA 2 km slope at most (degrees)" },
    elev_min: { type: "number" },
    elev_max: { type: "number" },
  }),
  fn("find_image", "One HiRISE observation of the search: position, status, segmented share, tier, links.", { id: { type: "string" } }),
  fn("composition", "Near-infrared composition (CRISM at 18-36 m, OMEGA at 1.5 km): is brain coral different from its surroundings in water, ice, clays, sulfates, pyroxene, olivine or dust? No arguments: the summary by vetting group. image: that HiRISE image's CRISM numbers and registration. part: crism (18 targeted scenes), survey (CRISM multispectral survey at 181 m: 108 confirmed places, the largest sample), references (fits of 31 reference spectra), omega, mms (Tianwen-1 visible bands at the images a strip crosses: brightness and colour only), or cassis (ExoMars TGO colour images at 4.6 m over a dozen images: brightness and colour in units of each image's scatter), or compare (do the instruments agree image by image: CRISM against CaSSIS and Tianwen-1, brightness against THEMIS night temperature).", {
    image: { type: "string" },
    part: { type: "string", enum: ["crism", "survey", "references", "omega", "mms", "cassis", "compare"] },
  }),
  fn("validation", "Rows of the validation table: what each component was checked against and the result. Optional search text.", { query: { type: "string" } }),
  fn("references", "The site's references. Optional search text.", { query: { type: "string" } }),
];

const num = (v: unknown, lo: number, hi: number, name: string): number | null => {
  if (v === undefined || v === null || v === "") return null;
  const x = Number(v);
  if (!Number.isFinite(x) || x < lo || x > hi) throw new RangeError(`${name} must be a number from ${lo} to ${hi}`);
  return x;
};

export function makeTools(c: Context): Tools {
  return {
    async story_numbers(a) {
      const path = typeof a.path === "string" ? a.path.trim() : "";
      if (!path) return JSON.stringify({ keys: Object.keys(c.story) });
      let v: unknown = c.story;
      for (const k of path.split(".")) {
        if (v === null || typeof v !== "object" || !(k in (v as object))) return JSON.stringify({ error: `no ${path} in story.json` });
        v = (v as Record<string, unknown>)[k];
      }
      return JSON.stringify({ path, value: v });
    },
    async estimate_rates(a) {
      const unvetted = (a.unvetted ?? DEFAULTS.unvetted) as Unvetted;
      if (!["tier", "hemisphere", "zero"].includes(unvetted)) throw new RangeError("unvetted must be tier, hemisphere or zero");
      const o: Options = {
        maybeWeight: num(a.maybe_weight, 0, 1, "maybe_weight") ?? DEFAULTS.maybeWeight,
        unvetted,
        binDeg: num(a.bin_deg, 1, 10, "bin_deg") ?? DEFAULTS.binDeg,
        ci15Min: num(a.ci15_min, -1, 1, "ci15_min"),
        slopeMax: num(a.slope_max, 0, 90, "slope_max"),
        elevMin: num(a.elev_min, -9000, 22000, "elev_min"),
        elevMax: num(a.elev_max, -9000, 22000, "elev_max"),
      };
      const e = estimate(c.results, c.env, o);
      const r1 = (x: number) => Math.round(x * 10) / 10;
      return JSON.stringify({
        choices: o,
        band_N: e.band.N.map(r1),
        band_S: e.band.S.map(r1),
        rate_30_50: { N: +e.bandRate.N.toFixed(4), S: +e.bandRate.S.toFixed(4) },
        precision: e.precision,
        calibration: e.calibration,
        images_kept: e.kept,
      });
    },
    async find_image(a) {
      const id = String(a.id ?? "").trim().toUpperCase();
      const i = c.results.id.indexOf(id);
      if (i < 0) return JSON.stringify({ error: `${id || "that id"} is not among the searched images` });
      return JSON.stringify({
        id,
        lat: +c.results.lat[i].toFixed(3),
        lon: +c.results.lon[i].toFixed(3),
        status: STATUS[c.results.status[i]],
        segmented_pct: +c.results.coverage[i].toFixed(2),
        tier: tierOf(c.results.coverage[i]),
        scale_m: c.results.scale[i],
        title: c.results.title[i],
        links: { map: `#/explore?id=${id}`, hirise: pdsPaths(id).page },
      });
    },
    async composition(a) {
      const comp = c.composition;
      if (!comp) return JSON.stringify({ error: "the composition file did not load" });
      const image = String(a.image ?? "").trim().toUpperCase();
      if (image) {
        if (!/^(ESP|PSP)_\d{6}_\d{4}$/.test(image)) throw new RangeError("image must look like ESP_016782_2205");
        const row = comp.crism.images[image];
        return JSON.stringify(row ? { image, ...(row as object) } : { error: `${image} has no CRISM targeted scene with a classifier mask (18 images do)`, images: Object.keys(comp.crism.images) });
      }
      const part = String(a.part ?? "");
      if (part && !["crism", "survey", "references", "omega", "mms", "cassis", "compare"].includes(part)) throw new RangeError("part must be crism, survey, references, omega, mms, cassis or compare");
      if (part === "survey") return JSON.stringify(comp.survey ?? { error: "no survey results in this build" });
      if (part === "mms") return JSON.stringify(comp.mms ?? { error: "no Tianwen-1 results in this build" });
      if (part === "compare") return JSON.stringify(comp.compare ?? { error: "no comparison in this build" });
      if (part === "cassis") return JSON.stringify(comp.cassis ?? { error: "no CaSSIS results in this build" });
      if (part === "references") return JSON.stringify(comp.references);
      if (part === "omega") return JSON.stringify(comp.omega);
      const { images, ...crism } = comp.crism;
      return JSON.stringify(part === "crism" ? { ...crism, images: Object.keys(images) } : { what: comp.what, crism: { ...crism, images: Object.keys(images) }, omega: comp.omega, mms: comp.mms, survey_note: "part: survey has the CRISM survey over 100 confirmed places; part: cassis has the CaSSIS colour images" });
    },
    async validation(a) {
      const q = String(a.query ?? "").toLowerCase();
      const rows = VALIDATION.filter((r) => !q || `${r.component} ${r.check} ${r.result}`.toLowerCase().includes(q));
      return JSON.stringify({ rows: rows.map(({ component, check, result, kind }) => ({ component, check, result, kind })) });
    },
    async references(a) {
      const q = String(a.query ?? "").toLowerCase();
      const rows = REFERENCES.filter((r) => !q || `${r.short} ${r.text}`.toLowerCase().includes(q));
      return JSON.stringify({ rows: rows.map(({ short, text, url }) => ({ short, text, url })) });
    },
  };
}
