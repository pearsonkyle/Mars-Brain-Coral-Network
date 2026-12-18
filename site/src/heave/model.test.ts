import { describe, expect, it } from "vitest";
import { measure } from "./metrics";
import { KW2003, createState, run, sortingKernel, step, validateParams, type HeaveParams } from "./model";

const small: HeaveParams = { ...KW2003, nx: 96, ny: 96 };

function total(a: ArrayLike<number>): number {
  let s = 0;
  for (let k = 0; k < a.length; k++) s += a[k];
  return s;
}

describe("bookkeeping", () => {
  it("keeps every stone, never stacks deeper than hMax, and repeats exactly for a seed", () => {
    const a = createState({ ...small, fill: 0.3, slopeX: 0.1 });
    const n = a.x.length;
    expect(n).toBe(Math.round(0.3 * 20 * 96 * 96));
    run(a, 120);
    expect(total(a.count)).toBe(n);
    expect(Math.max(...a.count)).toBeLessThanOrEqual(20);
    for (let k = 0; k < n; k++) {
      expect(a.x[k] >= 0 && a.x[k] < 96 && a.y[k] >= 0 && a.y[k] < 96).toBe(true);
    }
    // The counts are exactly the stones recounted from their stored positions.
    const recount = new Int32Array(96 * 96);
    for (let k = 0; k < n; k++) recount[Math.floor(a.y[k]) * 96 + Math.floor(a.x[k])]++;
    expect(Array.from(a.count)).toEqual(Array.from(recount));
    const b = run(createState({ ...small, fill: 0.3, slopeX: 0.1 }), 120);
    expect(Array.from(b.count)).toEqual(Array.from(a.count));
    const c = run(createState({ ...small, fill: 0.3, slopeX: 0.1, seed: 2 }), 120);
    expect(Array.from(c.count)).not.toEqual(Array.from(a.count));
  });

  it("rejects values outside their ranges with the name of the field", () => {
    expect(() => validateParams({ ...small, fill: 1.2 })).toThrow(/fill/);
    expect(() => validateParams({ ...small, nx: 4 })).toThrow(/nx/);
    expect(() => validateParams({ ...small, csq: -0.1 })).toThrow(/csq/);
    expect(() => validateParams({ ...small, hMax: 2.5 })).toThrow(/hMax/);
    expect(() => validateParams({ ...small, slopeX: Number.NaN })).toThrow(/slopeX/);
  });
});

describe("lateral sorting against its linear theory", () => {
  // Stones moving by dx = K grad(G*n) obey dn/dt = -div(n K grad(G*n)), so a
  // ripple n0 (1 + e cos kx) grows as exp(s t) with s = K n0 k^2 G(k), where
  // G(k) is the transform of the weights. The ripple is laid out by hand and
  // its growth in the stone counts is compared with that rate.
  it("grows a ripple at K n0 k² Ĝ(k)", () => {
    const nx = 64;
    const ny = 16;
    const n0 = 100;
    const k = (2 * Math.PI) / 32;
    const eps = 0.05;
    const K = 0.008;
    const side = 10;
    const xs = new Float32Array(nx * ny * n0);
    const ys = new Float32Array(nx * ny * n0);
    let q = 0;
    for (let j = 0; j < ny * side; j++) {
      for (let i = 0; i < nx * side; i++) {
        const x0 = (i + 0.5) / side;
        xs[q] = x0 - (eps / k) * Math.sin(k * x0);
        ys[q] = (j + 0.5) / side;
        q++;
      }
    }
    const p: HeaveParams = { ...KW2003, nx, ny, hMax: 200, kls: K, ksq: 0, kslope: 0 };
    const s = createState(p, { x: xs, y: ys });
    const amplitude = () => {
      let re = 0;
      for (let c = 0; c < nx * ny; c++) re += s.count[c] * Math.cos(k * ((c % nx) + 0.5));
      return (2 * re) / (nx * ny * n0);
    };
    const a0 = amplitude();
    expect(Math.abs(a0 / eps - 1)).toBeLessThan(0.05);
    const cycles = 20;
    for (let i = 0; i < cycles; i++) step(s);
    const kern = sortingKernel(p.dls);
    let g = 0;
    for (let m = 0; m < kern.w.length; m++) g += kern.w[m] * Math.cos(k * kern.dx[m]);
    const rate = K * n0 * k * k * g;
    const measured = Math.log(amplitude() / a0) / cycles;
    expect(rate).toBeGreaterThan(0.02);
    expect(Math.abs(measured / rate - 1)).toBeLessThan(0.05);
  });
});

describe("pattern transitions of Kessler & Werner (2003), Figure 3", () => {
  it("goes from islands to a labyrinth to circles as stone concentration rises (3A)", () => {
    const at = (fill: number) => measure(run(createState({ ...small, fill }), 300));
    const islands = at(0.2);
    const labyrinth = at(0.5);
    const circles = at(0.75);
    expect(islands.pattern).toBe("islands");
    expect(islands.soilDomains).toBe(1);
    expect(labyrinth.pattern).toBe("labyrinth");
    expect(circles.pattern).toBe("circles");
    expect(circles.stoneDomains).toBeLessThanOrEqual(2);
    expect(circles.soilDomains).toBeGreaterThan(8);
    for (const m of [islands, labyrinth, circles]) expect(m.sorted).toBeGreaterThan(0.9);
  });

  it("draws islands into downslope stripes on a 20° slope (3B)", () => {
    const flat = measure(run(createState({ ...small, fill: 0.1 }), 300));
    const slope = measure(run(createState({ ...small, fill: 0.1, slopeX: Math.tan((20 * Math.PI) / 180) }), 300));
    expect(flat.pattern).toBe("islands");
    expect(flat.anisotropy).toBeLessThan(0.1);
    expect(slope.pattern).toBe("stripes");
    const offAxis = Math.min(slope.axisDeg, 180 - slope.axisDeg);
    expect(offAxis).toBeLessThan(10);
  });

  it("draws islands into a net of narrow stone domains when squeezed stones are confined (3C, 4)", () => {
    const base = { ...small, fill: 0.2, hMax: 10, ksq: 3 };
    const free = measure(run(createState({ ...base, csq: 0 }), 400));
    const confined = measure(run(createState({ ...base, csq: 1 }), 400));
    expect(free.pattern).toBe("islands");
    expect(confined.pattern).toBe("polygons");
    expect(confined.stoneDomains).toBeLessThan(free.stoneDomains / 3);
    expect(confined.soilDomains).toBeGreaterThanOrEqual(3);
  });
});
