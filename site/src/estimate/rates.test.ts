import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { parseResults } from "../map/data";
import type { Story } from "../story/data";
import { DEFAULTS, estimate, halfMaxBand, rateBy, tierOf, tierPrecision } from "./rates";

const pub = (f: string) => JSON.parse(readFileSync(resolve(__dirname, "../../public/data", f), "utf8"));
const results = parseResults(pub("results.json"));
const env = pub("env.json");
const story = pub("story.json") as Story;

describe("tiers and rates", () => {
  it("bins segmented area as make_story.py does", () => {
    expect(tierOf(0)).toBe("none");
    expect(tierOf(0.05)).toBe("weak");
    expect(tierOf(2)).toBe("moderate");
    expect(tierOf(2.01)).toBe("strong");
  });
  it("gives the Bernoulli counting error", () => {
    const rows = rateBy(new Float64Array([1, 1.5, 3, 3.5]), new Float64Array([1, 0, 0.5, 0.5]), [0, 2, 4]);
    expect(rows[1].rate).toBeCloseTo(0.5);
    expect(rows[1].err).toBeCloseTo(Math.sqrt(0.5) / 2);
  });
  it("finds the half-maximum band of a peak", () => {
    expect(halfMaxBand([0, 1, 2, 3, 4], [0, 1, 2, 1, 0])).toEqual([1, 3]);
  });
});

describe("port of story/make_story.py", () => {
  it("reproduces the tier precisions", () => {
    const p = tierPrecision(results, DEFAULTS.maybeWeight);
    for (const t of ["strong", "moderate", "weak"] as const) {
      expect(p[t].n).toBe(story.tier_precision[t].n);
      expect(p[t].precision).toBeCloseTo(story.tier_precision[t].precision, 10);
    }
  });
  it("reproduces the latitude rates and the bands", () => {
    const e = estimate(results, env, DEFAULTS);
    story.latitude.rows.forEach((r, i) => {
      expect(e.rows[i].n).toBe(r.n);
      expect(e.rows[i].rate).toBeCloseTo(r.rate, 10);
    });
    expect(e.band.N[0]).toBeCloseTo(story.latitude.observed_band.N[0], 1);
    expect(e.band.N[1]).toBeCloseTo(story.latitude.observed_band.N[1], 1);
    expect(e.band.S[0]).toBeCloseTo(story.latitude.observed_band.S[0], 1);
    expect(e.band.S[1]).toBeCloseTo(story.latitude.observed_band.S[1], 1);
    expect(e.bandRate.N).toBeCloseTo(story.factors.N.band_rate, 10);
    expect(e.bandRate.S).toBeCloseTo(story.factors.S.band_rate, 10);
  });
});
