import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { ends, type RockClassifier, edgeSummary, median, nearest, siteAt, surveySummary, type MarsInputs, type RockEdges } from "./mars";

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

  it("reads rock counts on each side of an edge", () => {
    const band = (median: (number | null)[], scenes: number[]) => ({ median, scenes });
    const made: RockEdges = {
      edges_m: [-390, -260, -130, 0, 130, 260, 390, 520],
      summary: {
        relative_density: band([1.0, 0.9, 0.8, 0.6, 0.5, 0.4, 9], [10, 10, 10, 10, 10, 10, 1]),
        share_on_highs: band([0.46, 0.46, 0.47, 0.54, 0.58, 0.6, null], [10, 10, 10, 10, 10, 10, 0]),
      },
    };
    const e = edgeSummary(made);
    // Outside and inside leave out the cell next to the edge and bins that few scenes reach.
    expect(e.densityOutside).toBeCloseTo(0.95, 6);
    expect(e.densityFirstCell).toBeCloseTo(0.6, 6);
    expect(e.densityInside).toBeCloseTo(0.45, 6);
    expect(e.highsOutside).toBeCloseTo(0.46, 6);
    expect(e.highsInside).toBeCloseTo(0.59, 6);
    expect(e.cellM).toBe(130);
    expect(() => edgeSummary({ ...made, edges_m: [0, 130] })).toThrow(/bins/);
  });

  it("finds the step in the survey's rocks at the brain coral edge", () => {
    const real = JSON.parse(readFileSync(new URL("../../public/data/heave/rock_edges.json", import.meta.url), "utf8")) as RockEdges;
    const e = edgeSummary(real);
    // The ten-scene survey gives 0.51 for whole areas (Mars-Rock-Detector README).
    expect(e.densityInside).toBeGreaterThan(0.4);
    expect(e.densityInside).toBeLessThan(0.6);
    expect(e.densityOutside).toBeGreaterThan(0.9);
    expect(e.highsInside - e.highsOutside).toBeGreaterThan(0.08);
  });

  it("reads what the rock classifier's numbers say about the missing rocks", () => {
    const rc = JSON.parse(readFileSync(new URL("../../public/data/heave/rock_classifier.json", import.meta.url), "utf8")) as RockClassifier;
    const runs = JSON.parse(readFileSync(new URL("../../public/data/heave/scene_runs.json", import.meta.url), "utf8")) as {
      sizes: { grip_6_6_m: { share: number[] }; grip_1_5_m: { share: number[] } };
    };
    expect(() => ends([null, 1])).toThrow(/both ends/);
    // Raising the score cut from 0 to 0.95 moves the deficit by under 0.05: faint detections do not make it.
    const [all, sure] = ends(rc.summary.ratio_by_min_score.median);
    expect(Math.abs(sure - all)).toBeLessThan(0.05);
    // Larger rocks are rarer inside, the opposite of a cover that hides small rocks first.
    const [small, large] = ends(rc.summary.ratio_by_size.median);
    expect(large).toBeLessThan(small - 0.1);
    // Shadows are not shorter inside.
    expect(rc.summary.height_ratio_median).toBeGreaterThan(0.97);
    // Rocks of every size sit on high ground more often inside than outside.
    rc.summary.highs_by_size_inside.median.forEach((v, k) => expect(v as number).toBeGreaterThan((rc.summary.highs_by_size_outside.median[k] as number) + 0.05));
    // The model sorts every size alike when the whole layer grips the rocks, and the largest less when 1.5 m does.
    const deep = runs.sizes.grip_6_6_m.share;
    const shallow = runs.sizes.grip_1_5_m.share;
    expect(Math.abs(deep[4] - deep[0])).toBeLessThan(0.06);
    expect(shallow[4]).toBeLessThan(deep[4] - 0.03);
  });
});
