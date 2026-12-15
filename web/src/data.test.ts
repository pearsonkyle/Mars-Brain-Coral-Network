import { describe, expect, it } from "vitest";
import {
  bandSummary,
  extendToPoles,
  findCase,
  latLonToVector,
  nearestObliquity,
  segmentToTheta,
  type IceData,
} from "./data";

const ice: IceData = {
  lat: [30, 40, 50],
  obliquities: [25.19, 35],
  perihelia: [251, 71],
  cases: [
    { perihelion: 251, obliquity: 25.19, ice: [[50, 50]], brine: [], z_ice: [null, null, 0.5], cycles250: [0, 0, 0], tmax2cm: [null, null, 200] },
    { perihelion: 71, obliquity: 35, ice: [[40, 50]], brine: [[45, 50]], z_ice: [null, 0.3, 0.1], cycles250: [0, 0, 3], tmax2cm: [null, 230, 255] },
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

describe("segmentToTheta", () => {
  it("maps a latitude band to a polar-angle start and length", () => {
    expect(segmentToTheta([35, 70])).toEqual({ start: (20 * Math.PI) / 180, length: (35 * Math.PI) / 180 });
  });

  it("gives a minimum width to single-sample bands", () => {
    expect(segmentToTheta([50, 50]).length).toBeGreaterThan(0);
  });
});

describe("findCase and nearestObliquity", () => {
  it("returns the exact case", () => {
    expect(findCase(ice, 71, 35)?.ice).toEqual([[40, 50]]);
  });

  it("returns undefined when no case matches", () => {
    expect(findCase(ice, 71, 25.19)).toBeUndefined();
  });

  it("snaps a slider value to the nearest modelled obliquity", () => {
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

describe("extendToPoles", () => {
  it("carries bands that touch the grid edge to the pole and leaves the rest", () => {
    expect(extendToPoles([[-70, -50], [40, 70], [10, 20]])).toEqual([[-90, -50], [40, 90], [10, 20]]);
  });
});
