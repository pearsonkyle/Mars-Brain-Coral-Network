import { describe, expect, it } from "vitest";
import { cropWindow, greyFromRgba, gridFromInt16mm, largestWindow, parseHeightGrid, parsePixel } from "./input";

describe("cell size page input", () => {
  it("validates the pixel scale", () => {
    expect(parsePixel("0.25")).toBe(0.25);
    expect(parsePixel("abc")).toMatch(/number/);
    expect(parsePixel("0")).toMatch(/between/);
    expect(parsePixel("100")).toMatch(/between/);
  });

  it("reads grey levels as PIL does", () => {
    const g = greyFromRgba([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 10, 10, 10, 255], 2, 2);
    expect(Array.from(g.values)).toEqual([76.245, 149.685, 29.07, 10]);
  });

  it("reads a grid of heights and refuses gaps and ragged rows", () => {
    const row = (v: number) => Array.from({ length: 64 }, () => v).join(",");
    const ok = parseHeightGrid(Array.from({ length: 64 }, (_, i) => row(i)).join("\n"));
    expect(typeof ok).toBe("object");
    if (typeof ok === "object") expect([ok.width, ok.height, ok.values[64 * 3]]).toEqual([64, 64, 3]);
    expect(parseHeightGrid("1,2\n3,4")).toMatch(/64 rows/);
    const gap = Array.from({ length: 64 }, (_, i) => (i === 5 ? row(-32768) : row(1))).join("\n");
    expect(parseHeightGrid(gap, -32768)).toMatch(/Row 6/);
    const nan = Array.from({ length: 64 }, (_, i) => (i === 2 ? row(1).replace("1", "x") : row(1))).join("\n");
    expect(parseHeightGrid(nan)).toMatch(/Row 3, column 1/);
    const ragged = Array.from({ length: 64 }, (_, i) => (i === 9 ? `${row(1)},1` : row(1))).join("\n");
    expect(parseHeightGrid(ragged)).toMatch(/Row 10 holds 65/);
  });

  it("decodes millimetre heights", () => {
    const b = new Int16Array(64 * 64).fill(1500);
    expect(gridFromInt16mm(b.buffer, 64).values[7]).toBe(1.5);
    expect(() => gridFromInt16mm(b.buffer, 128)).toThrow(/expected/);
  });

  it("crops a window inside the grid", () => {
    const g = { values: Float64Array.from({ length: 300 * 200 }, (_, i) => i), width: 300, height: 200 };
    expect(largestWindow(g)).toBe(128);
    const w = cropWindow(g, 128, 290, 5);
    expect([w.x0, w.y0]).toEqual([172, 0]);
    expect(w.values[129]).toBe(300 + 173);
    expect(() => cropWindow(g, 256, 0, 0)).toThrow(/fit/);
  });
});
