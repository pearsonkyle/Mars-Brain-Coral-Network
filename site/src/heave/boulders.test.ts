import { describe, expect, it } from "vitest";
import { boulderRidgeTrough, createBoulders, discMean, mobilityOf, resolveContacts, sampleDiameter, stepBoulders, type Boulders } from "./boulders";
import { KW2003, boxMean, createState, run, step } from "./model";
import { makeRng } from "./rng";

/** Bessel J1 from its power series (enough terms for x below 10). */
function besselJ1(x: number): number {
  let term = x / 2;
  let sum = term;
  for (let m = 1; m < 40; m++) {
    term *= -(x * x) / (4 * m * (m + 1));
    sum += term;
  }
  return sum;
}

function one(x: number, y: number, d: number, mobility = 1): Boulders {
  return { x: Float32Array.of(x), y: Float32Array.of(y), d: Float32Array.of(d), mobility: Float32Array.of(mobility) };
}

describe("boulders", () => {
  it("averages a wave over a disc as 2 J1(kR) / (kR)", () => {
    // The mean of cos(kx) over a disc of radius R centred on a crest is 2 J1(kR)/(kR):
    // 1 for a small rock, zero at kR = 3.83, negative beyond.
    const nx = 64;
    const k = (2 * Math.PI) / 16;
    const f = new Float32Array(nx * nx);
    for (let j = 0; j < nx; j++) for (let i = 0; i < nx; i++) f[j * nx + i] = Math.cos(k * (i + 0.5 - 32));
    for (const R of [2, 4, 6, 3.8317 / k, 12]) {
      const exact = (2 * besselJ1(k * R)) / (k * R);
      expect(Math.abs(discMean(f, nx, nx, 32, 32, R) - exact)).toBeLessThan(0.03);
    }
    expect(Math.abs(discMean(f, nx, nx, 32, 32, 3.8317 / k))).toBeLessThan(0.03);
  });

  it("moves a lone rock by mobility × K × gradient, and not at all when rooted too deep", () => {
    const state = createState({ ...KW2003, nx: 32, ny: 32, fill: 0, ksq: 0, kls: 0.5 });
    state.work.gx.fill(0.4);
    state.work.gy.fill(-0.2);
    const free = one(10, 10, 2, mobilityOf(2, 10));
    const held = one(10, 10, 40, mobilityOf(40, 10));
    stepBoulders(free, state);
    stepBoulders(held, state);
    expect(free.x[0]).toBeCloseTo(10 + 0.5 * 0.4, 5);
    expect(free.y[0]).toBeCloseTo(10 - 0.5 * 0.2, 5);
    expect(held.x[0]).toBeCloseTo(10 + 0.25 * 0.5 * 0.4, 5);
    expect(mobilityOf(0.5, 10)).toBe(1);
    expect(() => mobilityOf(0, 10)).toThrow(/positive/);
  });

  it("separates overlapping rocks along their line, the small one moving more", () => {
    const b: Boulders = { x: Float32Array.of(10, 11), y: Float32Array.of(10, 10), d: Float32Array.of(2, 4), mobility: Float32Array.of(1, 1) };
    const left = resolveContacts(b, 64, 64, 10);
    expect(left).toBeLessThan(1e-3);
    expect(b.x[1] - b.x[0]).toBeCloseTo(3, 2);
    // Overlap was 2: shared 4 to 1 by area (16 against 4).
    expect(b.x[0]).toBeCloseTo(10 - 1.6, 2);
    expect(b.x[1]).toBeCloseTo(11 + 0.4, 2);
    expect(b.y[0]).toBeCloseTo(10, 6);
  });

  it("keeps a crowd of rocks apart across the periodic edge", () => {
    const state = createState({ ...KW2003, nx: 64, ny: 64, fill: 0 });
    const b = createBoulders(state, { count: 300, dMin: 1.2, d0: 0.5, dMax: 5, layer: 10 }, makeRng(3));
    expect(resolveContacts(b, 64, 64, 50)).toBeLessThan(0.05);
    for (let k = 0; k < 300; k++) expect(b.x[k] >= 0 && b.x[k] < 64 && b.y[k] >= 0 && b.y[k] < 64).toBe(true);
  });

  it("draws sizes from the exponential law it is given", () => {
    // N(>D) = exp(-(D - dMin)/d0): the median is dMin + d0 ln 2.
    const rng = makeRng(5);
    const d = Array.from({ length: 20000 }, () => sampleDiameter(rng(), 0.75, 0.32, 3)).sort((a, b) => a - b);
    expect(d[0]).toBeGreaterThanOrEqual(0.75);
    expect(d[d.length - 1]).toBeLessThanOrEqual(3);
    expect(d[10000]).toBeCloseTo(0.75 + 0.32 * Math.LN2, 1);
    const above1 = d.filter((v) => v >= 1).length;
    const above2 = d.filter((v) => v >= 2).length;
    expect(Math.log(above1 / above2)).toBeCloseTo(1 / 0.32, 0);
  });

  it("counts ridge and trough rocks on a relief drawn by hand", () => {
    const nx = 20;
    const z = new Float32Array(nx * nx);
    for (let j = 0; j < nx; j++) for (let i = 0; i < nx; i++) z[j * nx + i] = i < 4 ? 1 : i >= 16 ? -1 : 0;
    const xs = [0.5, 1.5, 2.5, 17.5, 10.5, 11.5];
    const b: Boulders = { x: Float32Array.from(xs), y: Float32Array.from(xs.map(() => 5.5)), d: Float32Array.from(xs.map(() => 0.5)), mobility: Float32Array.from(xs.map(() => 1)) };
    expect(boulderRidgeTrough(b, z, nx, nx, 0.2)).toEqual({ ratio: 3, ridge: 3, trough: 1 });
  });

  it("gathers mobile small rocks onto the stone domains and leaves rooted ones spread", () => {
    const params = { ...KW2003, nx: 96, ny: 96, fill: 0.2, csq: 1, ksq: 3, hMax: 10 };
    const count = (layer: number) => {
      const state = createState(params);
      const b = createBoulders(state, { count: 400, dMin: 1, d0: 0.4, dMax: 3, layer }, makeRng(9));
      for (let i = 0; i < 150; i++) {
        step(state);
        stepBoulders(b, state);
      }
      const z = boxMean(state.count, 96, 96, 2, new Float32Array(96 * 96), new Float32Array(96 * 96));
      return boulderRidgeTrough(b, z, 96, 96, 0.13).ridge / 400;
    };
    // Unsorted, 13% of the rocks sit on the highest 13% of the ground.
    expect(count(10)).toBeGreaterThan(0.4);
    expect(count(0.01)).toBeLessThan(0.2);
    expect(run(createState(params), 1).cycle).toBe(1);
  });
});
