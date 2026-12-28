import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { binRatios, covered, exponential, fitProcess, fitTail, fragmented, shadowUnderCover, shrunk, thinned } from "./deficit";
import { makeRng } from "./rng";

const D0 = 0.3;
const N = exponential(1000, D0);
const EDGES = [1.5, 1.75, 2, 2.5, 4];

describe("rock size spectrum under a process", () => {
  it("counts rocks larger than a size", () => {
    expect(N(0)).toBeCloseTo(1000, 9);
    expect(N(0.3)).toBeCloseTo(1000 / Math.E, 9);
    expect(() => exponential(-1, 0.3)).toThrow(/positive/);
    expect(() => exponential(1, 0)).toThrow(/positive/);
  });

  it("thins every size alike", () => {
    expect(binRatios(N, thinned(N, 0.5), EDGES)).toEqual(EDGES.slice(1).map(() => 0.5));
    expect(() => thinned(N, 1.5)).toThrow(/between 0 and 1/);
  });

  it("shrinks rocks: the ratio at size D is exp(-D (1/f - 1) / d0)", () => {
    const after = shrunk(N, 0.9);
    for (const d of [1, 2, 3]) expect(after(d) / N(d)).toBeCloseTo(Math.exp((-d * (1 / 0.9 - 1)) / D0), 9);
  });

  it("splits rocks into equal pieces that keep the volume", () => {
    const after = fragmented(N, 1, 2);
    // Two pieces of diameter D / 2^(1/3) each: twice the rocks that were larger than 2^(1/3) D.
    for (const d of [1, 2]) expect(after(d)).toBeCloseTo(2 * N(d * Math.cbrt(2)), 9);
    expect(fragmented(N, 0, 2)(1.3)).toBeCloseTo(N(1.3), 9);
    // Monte Carlo: draw diameters, split 40% of them in two, count.
    const rng = makeRng(4);
    const counts = [0, 0];
    const cut = 1.2;
    for (let k = 0; k < 400000; k++) {
      const d = -D0 * Math.log(1 - rng()) + 0.75;
      if (d > cut) counts[0]++;
      if (rng() < 0.4) {
        if (d / Math.cbrt(2) > cut) counts[1] += 2;
      } else if (d > cut) counts[1]++;
    }
    const shifted = (x: number) => N(Math.max(0, x - 0.75));
    expect(counts[1] / counts[0]).toBeCloseTo(fragmented(shifted, 0.4, 2)(cut) / shifted(cut), 1);
  });

  it("hides rocks lower than a cover and shortens the shadows of the rest", () => {
    const after = covered(N, 0.5, 0.5);
    expect(after(0.8)).toBeCloseTo(N(1), 9); // rocks under 1 m are 0.5 m tall and gone
    expect(after(1.5)).toBeCloseTo(N(1.5), 9);
    expect(shadowUnderCover(2, 0.5, 0.5)).toBeCloseTo(0.5, 9);
    expect(shadowUnderCover(0.8, 0.5, 0.5)).toBe(0);
  });

  it("recovers the slope of a measured tail", () => {
    const edges = Array.from({ length: 21 }, (_, k) => 1.5 + 0.125 * k);
    const density = binRatios(() => 1, N, edges).map((_, k) => N(edges[k]) - N(edges[k + 1]));
    expect(fitTail(edges, density, 1.5)).toBeCloseTo(D0, 6);
    expect(() => fitTail(edges, density, 9)).toThrow(/bins/);
  });

  it("finds the parameters that made a curve", () => {
    const target = binRatios(N, thinned(fragmented(N, 0.3, 2), 0.7), EDGES);
    const fit = fitProcess((p) => binRatios(N, thinned(fragmented(N, p[1], 2), p[0]), EDGES), target, [
      [0.5, 0.6, 0.7, 0.8],
      [0.1, 0.2, 0.3, 0.4],
    ]);
    expect(fit.params).toEqual([0.7, 0.3]);
    expect(fit.rms).toBeCloseTo(0, 9);
  });

  it("ranks the processes against the survey as the page says", () => {
    const runs = JSON.parse(readFileSync(new URL("../../public/data/heave/deficit_runs.json", import.meta.url), "utf8")) as {
      shadow_ratio_survey: number;
      merging: { iterations: number; counted_over_unsorted: number[] }[];
      processes: { name: string; rms: number; shadow_ratio: number }[];
    };
    const rms = (start: string) => (runs.processes.find((p) => p.name.startsWith(start)) as { rms: number; shadow_ratio: number });
    // The simulation as built keeps its rocks and misses by half; a cover misses as badly and halves the shadows.
    expect(rms("Sorting only").rms).toBeGreaterThan(0.3);
    expect(rms("A cover").rms).toBeGreaterThan(0.3);
    expect(rms("A cover").shadow_ratio).toBeLessThan(runs.shadow_ratio_survey - 0.3);
    // Fewer rocks with cracking or shrinking fits within 0.06; fewer rocks alone is within 0.11.
    expect(rms("Fewer rocks, and frost cracking").rms).toBeLessThan(0.06);
    expect(rms("Fewer rocks, and every rock shrinks").rms).toBeLessThan(0.06);
    expect(rms("Fewer rocks of every size").rms).toBeLessThan(0.11);
    expect(rms("Fewer rocks of every size").rms).toBeGreaterThan(rms("Fewer rocks, and frost cracking").rms);
    // Rocks pushed together by 10 iterations of sorting hide under 2% of any size class.
    const early = runs.merging.find((m) => m.iterations === 10) as { counted_over_unsorted: number[] };
    early.counted_over_unsorted.forEach((v) => expect(Math.abs(v - 1)).toBeLessThan(0.02));
  });
});
