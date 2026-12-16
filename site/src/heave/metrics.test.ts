import { describe, expect, it } from "vitest";
import { countDomains, orientation, ridgeTroughRatio, stoneMask, transectSpacing } from "./metrics";

const nx = 32;
const ny = 32;

/** Stripes along y, `period` cells apart and half as wide, 10 stones deep. */
function stripes(period: number): Int32Array {
  const c = new Int32Array(nx * ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) c[j * nx + i] = i % period < period / 2 ? 10 : 0;
  return c;
}

describe("pattern measurements on patterns drawn by hand", () => {
  it("counts domains across the periodic edge", () => {
    const m = new Uint8Array(nx * ny);
    for (const [i, j] of [[0, 5], [31, 5], [0, 6], [31, 6], [15, 20], [16, 20], [15, 21], [16, 21]]) m[j * nx + i] = 1;
    expect(countDomains(m, nx, ny, 1)).toBe(2);
    expect(countDomains(m, nx, ny, 0)).toBe(1);
  });

  it("measures the spacing, direction and anisotropy of stripes", () => {
    const c = stripes(8);
    const mask = stoneMask(c, 10);
    // Transects along x cross a stripe every 8 cells; those along y never do, so the mean of both is 16.
    expect(transectSpacing(mask, nx, ny)).toBeCloseTo(16, 6);
    const o = orientation(c, nx, ny);
    expect(o.anisotropy).toBeCloseTo(1, 6);
    expect(o.axisDeg).toBeCloseTo(90, 6);
    expect(countDomains(mask, nx, ny, 1)).toBe(4);
  });

  it("gives a checkerboard no preferred direction", () => {
    const c = new Int32Array(nx * ny);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) c[j * nx + i] = ((i >> 2) + (j >> 2)) % 2 ? 10 : 0;
    expect(orientation(c, nx, ny).anisotropy).toBeLessThan(1e-6);
    expect(transectSpacing(stoneMask(c, 10), nx, ny)).toBeCloseTo(8, 6);
  });

  it("returns the ridge to trough ratio that was put in", () => {
    // Half the ground holds 6 stones per cell and half holds 2, in wide bands.
    const c = new Int32Array(nx * ny);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) c[j * nx + i] = i < 16 ? 6 : 2;
    expect(ridgeTroughRatio(c, nx, ny, 1, 0.2)).toBeCloseTo(3, 6);
    c.fill(4);
    expect(ridgeTroughRatio(c, nx, ny, 1, 0.2)).toBeCloseTo(1, 6);
  });
});
