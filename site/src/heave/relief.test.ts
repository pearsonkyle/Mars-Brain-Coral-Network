import { describe, expect, it } from "vitest";
import { armour, diffuse, reliefStats, sortedRelief, sublimate } from "./relief";

const n = 64;

function wave(lambda: number, amp: number): Float32Array {
  const z = new Float32Array(n * n);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) z[j * n + i] = 5 + amp * Math.cos((2 * Math.PI * i) / lambda);
  return z;
}

function amplitude(z: Float32Array, lambda: number): number {
  let re = 0;
  for (let i = 0; i < n; i++) re += z[i] * Math.cos((2 * Math.PI * i) / lambda);
  return (2 * re) / n;
}

describe("erosion of the relief", () => {
  it("damps a wave as diffusion does: exp(-k² L² / 2) for a smoothing length L", () => {
    // Diffusion for a time t smears by L = sqrt(2 D t) and damps a wave of wavenumber k by exp(-D k² t).
    for (const [lambda, length] of [[16, 2], [32, 3], [16, 4], [8, 1]] as const) {
      const z = diffuse(wave(lambda, 1), n, n, length);
      const k = (2 * Math.PI) / lambda;
      const exact = Math.exp((-k * k * length * length) / 2);
      expect(Math.abs(amplitude(z, lambda) - exact)).toBeLessThan(0.02);
    }
  });

  it("keeps the mean height and leaves a flat surface flat", () => {
    const z = diffuse(wave(16, 1), n, n, 3);
    let mean = 0;
    for (const v of z) mean += v;
    expect(mean / z.length).toBeCloseTo(5, 4);
    const flat = diffuse(new Float32Array(n * n).fill(2), n, n, 5);
    expect(Math.max(...flat) - Math.min(...flat)).toBeLessThan(1e-5);
    expect(() => diffuse(z, n, n, -1)).toThrow(/smoothing/);
  });

  it("lowers bare ground by the ice lost and leaves covered ground where it was", () => {
    const count = new Int32Array(n * n);
    for (let j = 0; j < n; j++) for (let i = 0; i < 32; i++) count[j * n + i] = 10;
    const cover = armour(count, n, n, 10);
    expect(cover[n * 10 + 16]).toBe(1);
    expect(cover[n * 10 + 48]).toBe(0);
    const z = sortedRelief(count, n, n, 10, 0.4);
    expect(z[n * 10 + 16]).toBeCloseTo(0.4, 6);
    sublimate(z, cover, 3);
    expect(z[n * 10 + 16]).toBeCloseTo(0.4, 6);
    expect(z[n * 10 + 48]).toBeCloseTo(-3, 6);
    const stats = reliefStats(z, n, n, 0.5);
    expect(stats.range).toBeCloseTo(3.4, 5);
    // A 3.4 m step between cells 0.5 m apart, taken in three cells by the cover's smoothing.
    expect(stats.maxSlopeDeg).toBeGreaterThan(60);
    expect(reliefStats(diffuse(z, n, n, 4), n, n, 0.5).maxSlopeDeg).toBeLessThan(40);
  });
});
