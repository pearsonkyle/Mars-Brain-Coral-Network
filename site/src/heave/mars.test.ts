import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { median, nearest, siteAt, surveySummary, type MarsInputs } from "./mars";

const inputs = JSON.parse(readFileSync(new URL("../../public/data/heave/mars_inputs.json", import.meta.url), "utf8")) as MarsInputs;

describe("Mars inputs", () => {
  it("finds the nearest grid point", () => {
    expect(nearest([10, 20, 30], 24)).toBe(1);
    expect(nearest([10, 20, 30], 99)).toBe(2);
    expect(median([3, 1, 2])).toBe(2);
    expect(median([4, 1, 2, 3])).toBe(2.5);
  });

  it("carries the climate model's numbers through unchanged", () => {
    // Mars-Liquid-Water-Climatology README: no shallow ice that passes 250 K equatorward of 34°,
    // about 45 million crossings in 20 Myr in the northern band, 0.5 million in the last 5 Myr.
    expect(siteAt(inputs, 30, 35).cycles20Myr).toBe(0);
    const s = siteAt(inputs, 40, 45);
    expect(s.cycles20Myr).toBeGreaterThan(3e7);
    expect(s.cycles20Myr).toBeLessThan(8e7);
    expect(s.cycles5Myr / s.cycles20Myr).toBeLessThan(0.05);
    expect(s.cyclesPerYear).toBeGreaterThan(0);
    // 250 K reaches only centimetres down at every obliquity.
    for (const o of inputs.climate.obliquity) expect(siteAt(inputs, 40, o).thawDepthM as number).toBeLessThan(0.1);
    expect(siteAt(inputs, 40, 25.19).iceTableM).toBeNull();
    expect(() => siteAt(inputs, 120, 25)).toThrow(/latitude/);
  });

  it("summarises the ten-scene rock survey", () => {
    const s = surveySummary(inputs.survey);
    expect(s.scenes).toBe(10);
    // Mars-Rock-Detector README: fewer rocks in brain coral in 9 of 10 scenes; ridges richer than troughs in 8 of 10.
    expect(inputs.survey.filter((r) => r.density_ratio < 1).length).toBe(9);
    expect(inputs.survey.filter((r) => r.brain_coral_ridge_trough > 1).length).toBe(8);
    expect(s.ridgeTroughBrainCoral).toBeGreaterThan(1.1);
    expect(s.ridgeTroughOutside).toBeLessThan(1.05);
  });
});
