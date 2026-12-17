import { describe, expect, it } from "vitest";
import fixtures from "./fixtures.json";
import { binPatch, fft2, measureWavelength, radialSpectrum, ringRelief } from "./measure";

interface Case {
  name: string;
  dtype: "uint8" | "int16mm";
  n: number;
  pixelM: number;
  options: { lamMin?: number };
  data: string;
  expected: Record<string, number | boolean>;
  spectrum: { k: number[]; p: number[]; counts: number[] };
  relief?: { rmsM: number; reliefM: number; p95p5M: number };
}

function decode(c: Case): Float64Array {
  const bytes = Uint8Array.from(Buffer.from(c.data, "base64"));
  if (c.dtype === "uint8") return Float64Array.from(bytes);
  const v = new Int16Array(bytes.buffer, bytes.byteOffset, bytes.length / 2);
  return Float64Array.from(v, (x) => x / 1000);
}

const close = (a: number, b: number, rel = 1e-6) => expect(Math.abs(a - b)).toBeLessThanOrEqual(rel * Math.max(1, Math.abs(b)));

describe("cell wavelength: the browser measures what brainterrain.cells measures", () => {
  for (const c of (fixtures as { cases: Case[] }).cases) {
    it(`${c.name}: spectrum and every number of the result`, () => {
      const z = decode(c);
      const s = radialSpectrum(z, c.n, c.pixelM);
      expect(Array.from(s.counts)).toEqual(c.spectrum.counts);
      s.p.forEach((v, i) => close(v, c.spectrum.p[i], 1e-8));
      const { result } = measureWavelength(z, c.n, c.pixelM, c.options);
      expect(result.significant).toBe(c.expected.significant);
      for (const key of ["wavelengthM", "excessWavelengthM", "peakK", "peakRatio", "significance", "widthRel", "anisotropy", "orientationDeg"] as const) {
        close(result[key], c.expected[key] as number);
      }
      if (c.relief) {
        const r = ringRelief(z, c.n, c.pixelM, result.wavelengthM);
        close(r.rmsM, c.relief.rmsM);
        close(r.reliefM, c.relief.reliefM);
        close(r.p95p5M, c.relief.p95p5M, 1e-4);
      }
    });
  }
});

describe("pieces against independent references", () => {
  it("2D FFT equals a direct DFT", () => {
    const n = 8;
    const re = Float64Array.from({ length: n * n }, (_, i) => Math.sin(i * 1.7) + (i % 5));
    const im = new Float64Array(n * n);
    const direct = (u: number, v: number) => {
      let a = 0, b = 0;
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
        const ang = (-2 * Math.PI * (u * y + v * x)) / n;
        a += re[y * n + x] * Math.cos(ang);
        b += re[y * n + x] * Math.sin(ang);
      }
      return [a, b];
    };
    const want = Array.from({ length: n * n }, (_, i) => direct(Math.floor(i / n), i % n));
    fft2(re, im, n);
    want.forEach(([a, b], i) => {
      close(re[i], a, 1e-10);
      close(im[i], b, 1e-10);
    });
    fft2(re, im, n, true);
    expect(re[7]).toBeCloseTo(Math.sin(7 * 1.7) + 2, 10);
  });

  it("a plane wave reads its wavelength, direction and crest-to-trough relief", () => {
    const n = 128, px = 1, lam = 16, amp = 0.7;
    const z = new Float64Array(n * n);
    // Crests run north-south: the wave vector points east (azimuth 90).
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) z[y * n + x] = amp * Math.cos((2 * Math.PI * x) / lam) + 0.01 * y;
    const { result } = measureWavelength(z, n, px, { lamMin: 4 });
    expect(result.significant).toBe(true);
    expect(Math.abs(result.wavelengthM / lam - 1)).toBeLessThan(0.03);
    expect(result.anisotropy).toBeGreaterThan(0.95);
    expect(Math.abs(result.orientationDeg - 90)).toBeLessThan(1);
    const r = ringRelief(z, n, px, lam);
    expect(Math.abs(r.reliefM / (2 * amp) - 1)).toBeLessThan(0.05);
  });

  it("white noise has no ring", () => {
    let seed = 7;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648) - 0.5;
    const z = Float64Array.from({ length: 128 * 128 }, rnd);
    expect(measureWavelength(z, 128, 0.5).result.significant).toBe(false);
  });

  it("rejects what it cannot measure", () => {
    expect(() => measureWavelength(new Float64Array(100 * 100), 100, 1)).toThrow(/power of two/);
    expect(() => measureWavelength(new Float64Array(32 * 32), 32, 1)).toThrow(/too small/);
    expect(() => measureWavelength(new Float64Array(64 * 64), 64, 0)).toThrow(/pixel size/);
    expect(() => measureWavelength(new Float64Array(64 * 64).fill(NaN), 64, 1)).toThrow(/finite/);
    expect(() => ringRelief(new Float64Array(64 * 64), 64, 1, 1)).toThrow(/wavelength/);
    expect(Array.from(binPatch([1, 2, 3, 4], 2, 2))).toEqual([2.5]);
  });
});
