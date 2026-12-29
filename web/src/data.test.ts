import { describe, expect, it } from "vitest";
import {
  bandCycles,
  bandSummary,
  cycleColor,
  cyclesOf,
  cyclesPrefix,
  decodeState,
  findCase,
  frameIndexAt,
  hasIce,
  latLonToVector,
  mapValue,
  nearestObliquity,
  northIceEdge,
  type HistoryFrame,
  type IceData,
} from "./data";

const ice: IceData = {
  lat: [30, 40, 50],
  obliquities: [25.19, 35],
  perihelia: [251, 71],
  cases: [
    { perihelion: 251, obliquity: 25.19, ice: [[50, 50]], brine: [], z_ice: [null, null, 0.5], cycles250: [0, 0, 0], tmax2cm: [null, null, 200], s: "AAAB", s273: "AAAA" },
    { perihelion: 71, obliquity: 35, ice: [[40, 50]], brine: [[45, 50]], z_ice: [null, 0.3, 0.1], cycles250: [0, 0, 3], tmax2cm: [null, 230, 255], s: "AAEF", s273: "AAEB" },
  ],
};

describe("latLonToVector", () => {
  it("puts the north pole on +y", () => {
    const [x, y, z] = latLonToVector(90, 0, 1);
    expect(y).toBeCloseTo(1);
    expect(Math.hypot(x, z)).toBeCloseTo(0);
  });

  it("keeps points on the sphere radius and treats 0-360 and -180-180 longitudes alike", () => {
    const a = latLonToVector(40, 270, 2);
    const b = latLonToVector(40, -90, 2);
    expect(Math.hypot(...a)).toBeCloseTo(2);
    a.forEach((v, i) => expect(v).toBeCloseTo(b[i]));
  });

  it("rejects latitudes outside -90..90", () => {
    expect(() => latLonToVector(91, 0, 1)).toThrow(RangeError);
  });
});

describe("findCase and nearestObliquity", () => {
  it("returns the exact case or undefined", () => {
    expect(findCase(ice, 71, 35)?.ice).toEqual([[40, 50]]);
    expect(findCase(ice, 71, 25.19)).toBeUndefined();
  });

  it("snaps to the nearest modelled obliquity", () => {
    expect(nearestObliquity(ice.obliquities, 33)).toBe(35);
    expect(nearestObliquity(ice.obliquities, 26)).toBe(25.19);
  });
});

describe("bandSummary", () => {
  it("averages the rate inside the band weighted by images searched", () => {
    const s = bandSummary({ lat: [30, 40, 41, 60], rate: [0, 0.2, 0.1, 0], n: [10, 10, 30, 10] }, [34, 44]);
    expect(s.rate).toBeCloseTo((0.2 * 10 + 0.1 * 30) / 40);
    expect(s.images).toBe(40);
  });
});

describe("state codes", () => {
  it("decodes base64 bytes and reads ice and cycles", () => {
    const codes = decodeState("AAEF"); // bytes 0, 1, 5
    expect(Array.from(codes)).toEqual([0, 1, 5]);
    expect(Array.from(codes, hasIce)).toEqual([false, true, true]);
    expect(Array.from(codes, cyclesOf)).toEqual([0, 0, 3]);
  });

  it("averages cycles inside a band and finds the polar ice edge", () => {
    const lat = [-40, 0, 38, 40, 42, 60];
    const codes = Uint8Array.from([12, 0, 0, 22, 12, 1]);
    expect(bandCycles(codes, lat, [39, 45])).toBeCloseTo(15);
    expect(bandCycles(codes, lat, [-45, -35])).toBeCloseTo(10);
    expect(bandCycles(codes, lat, [70, 80])).toBe(0);
    expect(northIceEdge(codes, lat)).toBe(40);
    expect(northIceEdge(Uint8Array.from([0, 0, 0, 0, 0, 0]), lat)).toBeUndefined();
  });

  it("accumulates cycles over frames", () => {
    const prefix = cyclesPrefix([Uint8Array.from([2, 5]), Uint8Array.from([1, 12])], 2);
    expect(prefix).toHaveLength(3);
    expect(Array.from(prefix[2])).toEqual([0, 13]);
  });
});

describe("cycleColor", () => {
  it("runs light to dark and clamps", () => {
    expect(cycleColor(1, 60)).toEqual([253, 212, 158]);
    expect(cycleColor(60, 60)).toEqual([179, 0, 0]);
    expect(cycleColor(500, 60)).toEqual([179, 0, 0]);
    const mid = cycleColor(30, 60);
    expect(mid[0]).toBeLessThan(253);
  });
});

describe("frameIndexAt", () => {
  it("finds the nearest frame", () => {
    const frames: HistoryFrame[] = [-10, -5, 0].map((t) => ({ t, obl: 25, e: 0.09, lsp: 251, s: "", s273: "" }));
    expect(frameIndexAt(frames, -6)).toBe(1);
    expect(frameIndexAt(frames, 3)).toBe(2);
  });
});

describe("mapValue", () => {
  it("inverts linear and log scaling", () => {
    expect(mapValue({ max: 100, log: false, unit: "", data: "" }, 0)).toBe(0);
    expect(mapValue({ max: 100, log: false, unit: "", data: "" }, 255)).toBeCloseTo(100);
    expect(mapValue({ max: 100, log: true, unit: "", data: "" }, 255)).toBeCloseTo(100);
    expect(mapValue({ max: 100, log: true, unit: "", data: "" }, 128)).toBeLessThan(50);
  });
});
