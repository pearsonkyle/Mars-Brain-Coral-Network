import { describe, expect, it } from "vitest";
import { KW2003, createState, run } from "./model";
import { columnProfile, craterFloor, craterRings, edgeActivity } from "./scenes";

describe("edge between active and inactive ground", () => {
  it("ramps activity from 1 to 0 across the edge", () => {
    const a = edgeActivity(64, 4, 32, 8);
    expect(a[10]).toBe(1);
    expect(a[60]).toBe(0);
    expect(a[31] + a[32]).toBeCloseTo(1, 5);
    expect(edgeActivity(64, 4, 32, 0)[31]).toBe(1);
    expect(edgeActivity(64, 4, 32, 0)[32]).toBe(0);
    expect(() => edgeActivity(64, 4, 99, 8)).toThrow(/edgeX/);
  });

  it("sorts stones on the active side and leaves the other side as it was laid", () => {
    const p = { ...KW2003, nx: 128, ny: 64, fill: 0.2, csq: 1, ksq: 3, hMax: 10 };
    const s = createState(p);
    s.activity = edgeActivity(128, 64, 64, 0);
    const before = Array.from(s.count);
    const x0 = Array.from(s.x);
    run(s, 80);
    // No stone that started on the inactive side has moved.
    for (let k = 0; k < x0.length; k++) if (x0[k] >= 64) expect(s.x[k]).toBe(x0[k]);
    // Active side: stones gathered into deep stacks; inactive side: none deeper than chance laid them.
    const deep = (from: number, to: number) => {
      let n = 0;
      for (let j = 0; j < 64; j++) for (let i = from; i < to; i++) if (s.count[j * 128 + i] >= 5) n++;
      return n / ((to - from) * 64);
    };
    expect(deep(8, 56)).toBeGreaterThan(0.1);
    expect(deep(72, 120)).toBeLessThan(0.08);
    expect(s.count.reduce((a, b) => a + b, 0)).toBe(before.reduce((a, b) => a + b, 0));
  });

  it("averages columns into a profile", () => {
    const v = new Float32Array(8 * 2);
    for (let j = 0; j < 2; j++) for (let i = 0; i < 8; i++) v[j * 8 + i] = i;
    expect(columnProfile(v, 8, 2, 4)).toEqual([1.5, 5.5]);
  });
});

describe("crater floor", () => {
  it("slopes towards the centre, steeper outwards, reaching the rim slope at the edge", () => {
    const c = craterFloor(128, 128, 20, 60);
    const at = (i: number, j: number) => ({ gx: c.slope.gx[j * 128 + i], gy: c.slope.gy[j * 128 + i] });
    const east = at(64 + 30, 64);
    expect(east.gx).toBeLessThan(0);
    expect(Math.abs(east.gy)).toBeLessThan(0.02 * Math.abs(east.gx));
    // Half way out the gradient is half of tan(20 deg).
    expect(Math.hypot(east.gx, east.gy)).toBeCloseTo((Math.tan((20 * Math.PI) / 180) * 30.5) / 60, 4);
    const north = at(64, 64 - 59);
    expect(north.gy).toBeGreaterThan(0);
    expect(Math.hypot(north.gx, north.gy)).toBeCloseTo((Math.tan((20 * Math.PI) / 180) * 58.5) / 60, 2);
    expect(c.activity[0]).toBe(0);
    expect(c.activity[64 * 128 + 64]).toBe(1);
  });

  it("reads radial stripes as +1 and rings as -1", () => {
    const n = 128;
    const c = craterFloor(n, n, 20, 60);
    const s = createState({ ...KW2003, nx: n, ny: n, fill: 0 });
    const paint = (f: (r: number, a: number) => boolean) => {
      for (let j = 0; j < n; j++) {
        for (let i = 0; i < n; i++) {
          const dx = i + 0.5 - n / 2;
          const dy = j + 0.5 - n / 2;
          s.count[j * n + i] = f(Math.hypot(dx, dy), Math.atan2(dy, dx)) ? 10 : 0;
        }
      }
    };
    paint((_, a) => Math.cos(12 * a) > 0);
    for (const ring of craterRings(s, c, 20).slice(1)) expect(ring.radialness).toBeGreaterThan(0.8);
    paint((r) => Math.cos((2 * Math.PI * r) / 10) > 0);
    for (const ring of craterRings(s, c, 20).slice(1)) expect(ring.radialness).toBeLessThan(-0.8);
    expect(craterRings(s, c, 20)[3].slopeDeg).toBeCloseTo((Math.atan(Math.tan((20 * Math.PI) / 180) * 0.875) * 180) / Math.PI, 6);
  });
});
