import { describe, expect, it } from "vitest";
import { decodeGrid, diverging, outsideRange, placeBox, sequential } from "./layers";

const b64 = (a: ArrayLike<number>, T: typeof Uint8Array | typeof Int8Array | typeof Uint16Array) =>
  Buffer.from(new T(Array.from(a)).buffer).toString("base64");

describe("site layers", () => {
  it("decodes int8 with a scale and a missing value", () => {
    const g = decodeGrid({ encoding: "int8", data: b64([-128, -20, 0, 40], Int8Array), scale: 0.05, missing: -128 }, 4);
    expect(Number.isNaN(g[0])).toBe(true);
    expect(g[1]).toBeCloseTo(-1);
    expect(g[3]).toBeCloseTo(2);
  });
  it("decodes little-endian uint16 and uint8", () => {
    expect(Array.from(decodeGrid({ encoding: "uint16", data: b64([1, 300, 65535], Uint16Array) }, 3))).toEqual([1, 300, 65535]);
    expect(Array.from(decodeGrid({ encoding: "uint8", data: b64([0, 1], Uint8Array) }, 2))).toEqual([0, 1]);
  });
  it("refuses a grid of the wrong size", () => {
    expect(() => decodeGrid({ encoding: "uint8", data: b64([0, 1], Uint8Array) }, 3)).toThrow();
  });
  it("ramps: gray at zero, blue when cold, clipped", () => {
    expect(diverging(0, 1)).toEqual([128, 134, 144]);
    expect(diverging(-5, 1)).toEqual([59, 130, 246]);
    expect(sequential(-5, 0, 100)).toEqual(sequential(0, 0, 100));
    expect(sequential(500, 0, 100)).toEqual([120, 240, 210]);
  });
  it("says when a site is outside its null range", () => {
    const m = { label: "", unit: "", source: "", around: 0, random_lo: -0.2, random_hi: 0.2 };
    expect(outsideRange({ ...m, inside: -0.5 })).toBe("below");
    expect(outsideRange({ ...m, inside: 0.1 })).toBe(null);
    expect(outsideRange({ ...m, inside: null })).toBe(null);
  });
  it("places a lat/lon map over an image", () => {
    const img = { south: 40, north: 41, west: 10, east: 10.5 };
    expect(placeBox(img, img)).toEqual({ left: 0, top: 0, width: 100, height: 100 });
    const p = placeBox({ south: 39.5, north: 41.5, west: 9.75, east: 10.75 }, img);
    expect(p).toEqual({ left: -50, top: -50, width: 200, height: 200 });
  });
});

import { byteStretch } from "../components/SiteLayers";
describe("CRISM stretch", () => {
  it("ignores no-data bytes and spans the 2-98% range", () => {
    const v = new Uint8Array(1000).map((_, i) => (i < 100 ? 255 : 10 + ((i * 7) % 90)));
    const [lo, hi] = byteStretch(v)!;
    expect(lo).toBeGreaterThanOrEqual(10);
    expect(hi).toBeLessThanOrEqual(99);
    expect(byteStretch(new Uint8Array([255, 255]))).toBe(null);
  });
});
