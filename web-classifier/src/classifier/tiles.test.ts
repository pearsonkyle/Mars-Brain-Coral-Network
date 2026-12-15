import { describe, expect, it } from "vitest";
import { coralMask, extractTiles, makePreview, removeIsolated, tileGrid } from "./tiles";

describe("tiles", () => {
  it("grids like view_as_windows with step = size", () => {
    expect(tileGrid(7653, 15480, 128)).toEqual({ nx: 59, ny: 120, size: 128 });
    expect(tileGrid(100, 100, 128)).toEqual({ nx: 0, ny: 0, size: 128 });
  });

  it("extracts row-major tiles", () => {
    const width = 6, height = 4;
    const px = Uint16Array.from({ length: width * height }, (_, i) => i);
    const grid = tileGrid(width, height, 2); // 3 x 2 tiles
    const out = new Float32Array(2 * 4);
    extractTiles(px, width, grid, 3, 2, out); // second row: tiles 3 and 4
    expect(Array.from(out)).toEqual([12, 13, 18, 19, 14, 15, 20, 21]);
  });

  it("thresholds scores by argmax", () => {
    expect(Array.from(coralMask(Float32Array.from([0.9, 0.1, 0.2, 0.7, 0.5, 0.5]), 3))).toEqual([1, 0, 0]);
  });

  it("removes isolated tiles but keeps diagonal pairs", () => {
    const m = Uint8Array.from([
      1, 0, 0, 0,
      0, 0, 0, 1,
      0, 0, 1, 0,
      0, 0, 0, 0,
    ]);
    expect(Array.from(removeIsolated(m, 4, 4))).toEqual([
      0, 0, 0, 0,
      0, 0, 0, 1,
      0, 0, 1, 0,
      0, 0, 0, 0,
    ]);
  });

  it("makes a stretched preview that keeps no-data black", () => {
    const px = Uint16Array.from({ length: 64 }, (_, i) => (i < 8 ? 0 : 100 + i));
    const p = makePreview(px, 8, 8, 4);
    expect([p.width, p.height, p.step]).toEqual([4, 4, 2]);
    expect(p.rgba[0]).toBe(0);
    expect(p.rgba[p.rgba.length - 4]).toBeGreaterThan(200);
  });
});
