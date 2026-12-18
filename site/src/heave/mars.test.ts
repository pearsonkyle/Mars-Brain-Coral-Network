import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { rangeText, type Observables, ends, type RockClassifier, edgeSummary, median, nearest, siteAt, surveySummary, type MarsInputs, type RockEdges, freezeVerdict, type FreezeDepth } from "./mars";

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
    expect(Math.abs(sure - all)).toBeLessThan(0.07);
    // Larger rocks look rarer inside, but the detector also finds fewer planted large rocks there:
    // divided by that recovery, the ratio is flat within 0.05 up to 2 m.
    const [small, large] = ends(rc.summary.ratio_by_size.median);
    expect(large).toBeLessThan(small - 0.1);
    const fixed = (rc.summary.ratio_by_size_corrected as { median: number[] }).median;
    expect(Math.max(...fixed.slice(0, 4)) - Math.min(...fixed.slice(0, 4))).toBeLessThan(0.05);
    expect(fixed[4]).toBeGreaterThan(large + 0.15);
    // Shadows are not shorter inside.
    expect(rc.summary.height_ratio_median).toBeGreaterThan(0.97);
    // Rocks of every size sit on high ground more often inside than outside.
    rc.summary.highs_by_size_inside.median.forEach((v, k) => expect(v as number).toBeGreaterThan((rc.summary.highs_by_size_outside.median[k] as number) + 0.04));
    // The model sorts every size alike when the whole layer grips the rocks, and the largest less when 1.5 m does.
    const deep = runs.sizes.grip_6_6_m.share;
    const shallow = runs.sizes.grip_1_5_m.share;
    expect(Math.abs(deep[4] - deep[0])).toBeLessThan(0.06);
    expect(shallow[4]).toBeLessThan(deep[4] - 0.03);
  });

  it("sets the model's numbers against the measurements", () => {
    const o = JSON.parse(readFileSync(new URL("../../public/data/heave/observables.json", import.meta.url), "utf8")) as Observables;
    expect(rangeText([0.161, 0.224], "ratio")).toBe("0.16 to 0.22");
    expect(rangeText([-2.52, -1.92], "m")).toBe("-2.52 to -1.92 m");
    expect(rangeText([0, 10], "°")).toBe("0 to 10°");
    expect(rangeText([0.5, 0.501], "share")).toBe("0.50");
    // The Fourier wavelength is 1.3 to 1.9 freezing layers, so 20 m ridges need a layer near 12 m.
    expect(o.derived.wavelength_over_layer_range[0]).toBeGreaterThan(1.2);
    expect(o.derived.wavelength_over_layer_range[1]).toBeLessThan(2);
    expect(o.derived.layer_m.median).toBeGreaterThan(10);
    expect(o.derived.layer_m.median).toBeLessThan(14);
    // Ten times more sorting moves the wavelength by under a third: it does not record moisture well.
    expect(o.derived.wavelength_gain_per_tenfold_sorting).toBeLessThan(1.35);
    const verdict = (start: string) => (o.comparison.find((c) => c.quantity.startsWith(start)) as { verdict: string }).verdict;
    expect(verdict("Rocks on high ground inside brain coral, early")).toBe("agrees");
    expect(verdict("Rocks on high ground, finished")).toBe("differs");
    expect(verdict("Relief ÷ wavelength")).toBe("differs");
    // On terrain heights the pattern is only a little more directional than the model's level ground.
    expect(verdict("Pattern anisotropy on level ground")).toBe("within 2 errors");
    // Matched in slope and corrected for detection per site, the survey no longer shows a deficit.
    expect(verdict("Rock density")).toBe("agrees");
    expect(verdict("Slope of brain coral")).toBe("agrees");
  });
});

describe("freezeVerdict", () => {
  const f: FreezeDepth = {
    layer_needed_m: [9, 12, 15],
    cases: [
      { ground: "dry", skin_depth_m: 1, threshold_K: 250, deepest_m: 1.2, warmest_mean_K: 220, mean_needed_K: { a: 249, b: 250 } },
      { ground: "icy", skin_depth_m: 4, threshold_K: 250, deepest_m: 4, warmest_mean_K: 220, mean_needed_K: { a: 236, b: 246 } },
      { ground: "icy", skin_depth_m: 4, threshold_K: 273, deepest_m: 1.8, warmest_mean_K: 220, mean_needed_K: { a: 260 } },
    ],
    thermal_contraction: { crack_depth_for_measured_spacing_m: [5, 6.7], crack_depth_m: {}, spacing_m: {} },
  };
  it("takes the ground that lets the temperature deepest and the smallest warming that would do", () => {
    const v = freezeVerdict(f, 250);
    expect(v.ground).toBe("icy");
    expect(v.deepestM).toBe(4);
    expect(v.meanGapK).toBe(16);
  });
  it("refuses a threshold the file does not hold", () => {
    expect(() => freezeVerdict(f, 200)).toThrow();
  });
});
