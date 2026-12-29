/**
 * The dominant wavelength of a brain coral patch from its 2D Fourier spectrum: a line-for-line port
 * of `measure_wavelength` and `ring_relief` in python/src/brainterrain/cells.py, so a measurement made
 * in the browser is the one the survey made (cells.test.ts checks both against Python's numbers).
 *
 * Patches are square, n x n with n a power of two (the radix-2 FFT); rows run south, columns east.
 */

export const MIN_SIZE = 64;
/** Scatter of log power in one radial bin of a Hann-windowed Gaussian field is LOG_SCATTER / sqrt(pixels). */
export const LOG_SCATTER = 1.87;

export interface WavelengthResult {
  /** 1 / peak wavenumber of the power over the background (NaN when no ring). */
  wavelengthM: number;
  /** 1 / peak wavenumber of the power minus the background (NaN when no ring). */
  excessWavelengthM: number;
  peakK: number;
  peakRatio: number;
  significance: number;
  widthRel: number;
  anisotropy: number;
  orientationDeg: number;
  significant: boolean;
}

export interface Spectrum {
  /** Wavenumber of each radial bin, cycles per metre. */
  k: Float64Array;
  /** Mean power in each bin. */
  p: Float64Array;
  counts: Int32Array;
}

export interface Measurement {
  result: WavelengthResult;
  spectrum: Spectrum;
  /** Indices into the spectrum used for the fit, and the fitted background there. */
  fitIndex: Int32Array;
  background: Float64Array;
}

export interface MeasureOptions {
  lamMin?: number;
  lamMax?: number;
  minSignificance?: number;
  minRatio?: number;
}

/** In-place radix-2 FFT of one line (re, im), stride 1. */
function fft1(re: Float64Array, im: Float64Array, inverse = false): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (sign * 2 * Math.PI) / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k;
        const b = a + len / 2;
        const tr = re[b] * cr - im[b] * ci;
        const ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr;
        im[b] = im[a] - ti;
        re[a] += tr;
        im[a] += ti;
        const t = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = t;
      }
    }
  }
  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

/** 2D FFT of an n x n row-major array, in place. */
export function fft2(re: Float64Array, im: Float64Array, n: number, inverse = false): void {
  const lr = new Float64Array(n);
  const li = new Float64Array(n);
  for (let r = 0; r < n; r++) {
    lr.set(re.subarray(r * n, r * n + n));
    li.set(im.subarray(r * n, r * n + n));
    fft1(lr, li, inverse);
    re.set(lr, r * n);
    im.set(li, r * n);
  }
  for (let c = 0; c < n; c++) {
    for (let r = 0; r < n; r++) {
      lr[r] = re[r * n + c];
      li[r] = im[r * n + c];
    }
    fft1(lr, li, inverse);
    for (let r = 0; r < n; r++) {
      re[r * n + c] = lr[r];
      im[r * n + c] = li[r];
    }
  }
}

/** numpy.fft.fftfreq(n, d). */
export function fftfreq(n: number, d: number): Float64Array {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = (i < Math.ceil(n / 2) ? i : i - n) / (n * d);
  return out;
}

function check(img: ArrayLike<number>, n: number, pixelM: number): void {
  if (!(Number.isFinite(pixelM) && pixelM > 0)) throw new Error(`pixel size must be a positive number of metres, got ${pixelM}`);
  if (!Number.isInteger(n) || n < MIN_SIZE) throw new Error(`patch is too small: ${n} px, need at least ${MIN_SIZE}`);
  if ((n & (n - 1)) !== 0) throw new Error(`patch side must be a power of two, got ${n}`);
  if (img.length !== n * n) throw new Error(`patch must hold ${n} x ${n} values, got ${img.length}`);
  for (let i = 0; i < img.length; i++) {
    if (!Number.isFinite(img[i])) throw new Error("patch must be finite everywhere (mask no-data before measuring)");
  }
}

/** Solve a small symmetric system by Gaussian elimination with partial pivoting. */
function solve(a: number[][], b: number[]): number[] {
  const m = b.length;
  const A = a.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < m; c++) {
    let p = c;
    for (let r = c + 1; r < m; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]];
    if (A[c][c] === 0) continue;
    for (let r = c + 1; r < m; r++) {
      const f = A[r][c] / A[c][c];
      for (let k = c; k <= m; k++) A[r][k] -= f * A[c][k];
    }
  }
  const x = new Array<number>(m).fill(0);
  for (let r = m - 1; r >= 0; r--) {
    let s = A[r][m];
    for (let k = r + 1; k < m; k++) s -= A[r][k] * x[k];
    x[r] = A[r][r] === 0 ? 0 : s / A[r][r];
  }
  return x;
}

/** Remove the best-fitting plane (illumination and albedo gradients across the patch). */
export function detrend(img: ArrayLike<number>, n: number): Float64Array {
  let s1 = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, sz = 0, sxz = 0, syz = 0;
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const z = img[y * n + x];
      s1 += 1; sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y;
      sz += z; sxz += x * z; syz += y * z;
    }
  }
  const [c0, cx, cy] = solve([[s1, sx, sy], [sx, sxx, sxy], [sy, sxy, syy]], [sz, sxz, syz]);
  const out = new Float64Array(n * n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) out[y * n + x] = img[y * n + x] - (c0 + cx * x + cy * y);
  return out;
}

/** Mean of each factor x factor block (the same ground at a coarser pixel scale). */
export function binPatch(img: ArrayLike<number>, n: number, factor: number): Float64Array {
  if (!Number.isInteger(factor) || factor < 1 || n % factor) throw new Error(`factor ${factor} must be 1 or more and divide ${n}`);
  const m = n / factor;
  const out = new Float64Array(m * m);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) out[Math.floor(y / factor) * m + Math.floor(x / factor)] += img[y * n + x];
  const f2 = factor * factor;
  for (let i = 0; i < out.length; i++) out[i] /= f2;
  return out;
}

function power2d(img: ArrayLike<number>, n: number, pixelM: number): Float64Array {
  check(img, n, pixelM);
  const re = detrend(img, n);
  const h = new Float64Array(n);
  for (let i = 0; i < n; i++) h[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1)); // numpy.hanning
  let m2 = 0;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) m2 += (h[y] * h[x]) ** 2;
  const norm = Math.sqrt(m2 / (n * n));
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) re[y * n + x] *= (h[y] * h[x]) / norm;
  const im = new Float64Array(n * n);
  fft2(re, im, n);
  const p = new Float64Array(n * n);
  for (let i = 0; i < p.length; i++) p[i] = re[i] * re[i] + im[i] * im[i];
  return p;
}

/** Radially averaged power spectrum in bins one fundamental wide, from the first bin to Nyquist. */
export function radialSpectrum(img: ArrayLike<number>, n: number, pixelM: number): Spectrum {
  const power = power2d(img, n, pixelM);
  const kf = fftfreq(n, pixelM);
  const dk = 1 / (n * pixelM);
  const nb = n / 2;
  const sums = new Float64Array(nb);
  const counts = new Int32Array(nb);
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const idx = Math.round(Math.hypot(kf[c], kf[r]) / dk);
      if (idx >= 1 && idx <= nb) {
        sums[idx - 1] += power[r * n + c];
        counts[idx - 1] += 1;
      }
    }
  }
  const k = new Float64Array(nb);
  const p = new Float64Array(nb);
  for (let i = 0; i < nb; i++) {
    k[i] = (i + 1) * dk;
    p[i] = sums[i] / Math.max(counts[i], 1);
  }
  return { k, p, counts };
}

function smooth3(v: Float64Array): Float64Array {
  const out = Float64Array.from(v);
  for (let i = 1; i < v.length - 1; i++) out[i] = (v[i - 1] + v[i] + v[i + 1]) / 3;
  return out;
}

const TINY = 2.2250738585072014e-308;

/** Best A k^-beta + C (A, C >= 0) in relative error over the bins in `use`, each octave weighted alike. */
function fitFloorLaw(k: Float64Array, p: Float64Array, use: boolean[]): Float64Array {
  const ix = use.flatMap((u, i) => (u ? [i] : []));
  let best: Float64Array | null = null;
  let bestCost = Infinity;
  for (let s = 0; s <= 120; s++) {
    const beta = s * 0.05;
    const d0 = ix.map((i) => (Math.sqrt(1 / k[i]) * k[i] ** -beta) / p[i]);
    const d1 = ix.map((i) => Math.sqrt(1 / k[i]) / p[i]);
    const t = ix.map((i) => Math.sqrt(1 / k[i]));
    const dot = (a: number[], b: number[]) => a.reduce((acc, v, j) => acc + v * b[j], 0);
    let coef = solve([[dot(d0, d0), dot(d0, d1)], [dot(d0, d1), dot(d1, d1)]], [dot(d0, t), dot(d1, t)]);
    if (coef[1] < 0) coef = [Math.max(dot(d0, t) / dot(d0, d0), 0), 0];
    if (coef[0] < 0) coef = [0, Math.max(dot(d1, t) / dot(d1, d1), 0)];
    let cost = 0;
    for (let j = 0; j < ix.length; j++) cost += (d0[j] * coef[0] + d1[j] * coef[1] - t[j]) ** 2;
    if (cost < bestCost) {
      bestCost = cost;
      best = k.map((kk) => coef[0] * kk ** -beta + coef[1]);
    }
  }
  return (best as Float64Array).map((v) => Math.max(v, TINY));
}

function median(v: number[]): number {
  const s = [...v].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Power law plus a white floor, refitted with the bins above it (the ring) left out. */
function background(k: Float64Array, p: Float64Array, sigma: Float64Array, iterations = 15): Float64Array {
  let use = Array.from(k, () => true);
  let bg = fitFloorLaw(k, p, use);
  for (let it = 0; it < iterations; it++) {
    const resid = Array.from(p, (v, i) => Math.log(v) - Math.log(bg[i]));
    const ru = resid.filter((_, i) => use[i]);
    const med = median(ru);
    const mad = 1.4826 * median(ru.map((v) => Math.abs(v - med)));
    const next = resid.map((r, i) => r < 3 * Math.max(sigma[i], mad));
    if (next.filter(Boolean).length < 8 || next.every((v, i) => v === use[i])) break;
    use = next;
    bg = fitFloorLaw(k, p, use);
  }
  return bg;
}

function parabolaPeak(k: Float64Array, y: Float64Array, j: number): number {
  if (!(j > 0 && j < k.length - 1)) return k[j];
  const [x0, x1, x2] = [Math.log(k[j - 1]), Math.log(k[j]), Math.log(k[j + 1])];
  const [y0, y1, y2] = [y[j - 1], y[j], y[j + 1]];
  const denom = (x0 - x1) * (x0 - x2) * (x1 - x2);
  const a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom;
  const b = (x2 ** 2 * (y0 - y1) + x1 ** 2 * (y2 - y0) + x0 ** 2 * (y1 - y2)) / denom;
  if (a >= 0) return k[j];
  return Math.min(Math.max(Math.exp(-b / (2 * a)), k[j - 1]), k[j + 1]);
}

/** Second angular moment of the power in the ring: strength (0-1) and azimuth of the wave vector. */
function orientation(img: ArrayLike<number>, n: number, pixelM: number, k0: number, widthRel: number): [number, number] {
  const power = power2d(img, n, pixelM);
  const kf = fftfreq(n, pixelM);
  let sw = 0, zr = 0, zi = 0;
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const kx = kf[c];
      const ky = kf[r];
      if (Math.abs(Math.hypot(kx, ky) - k0) > widthRel * k0) continue;
      const az = Math.atan2(kx, -ky); // rows run south: azimuth from north
      const w = power[r * n + c];
      sw += w;
      zr += w * Math.cos(2 * az);
      zi += w * Math.sin(2 * az);
    }
  }
  if (sw === 0) return [NaN, NaN];
  const deg = ((Math.atan2(zi, zr) / 2) * 180) / Math.PI;
  return [Math.hypot(zr, zi) / sw, ((deg % 180) + 180) % 180];
}

/** Dominant wavelength of a square patch (n x n, row-major) with pixels of `pixelM` metres. */
export function measureWavelength(img: ArrayLike<number>, n: number, pixelM: number, opts: MeasureOptions = {}): Measurement {
  const { lamMin = 2, lamMax = 40, minSignificance = 6, minRatio = 2 } = opts;
  if (!(lamMin > 0 && lamMin < lamMax)) throw new Error(`wavelength range must satisfy 0 < min < max, got ${lamMin}, ${lamMax}`);
  const spectrum = radialSpectrum(img, n, pixelM);
  const { k, p, counts } = spectrum;
  const fitIdx: number[] = [];
  for (let i = 0; i < k.length; i++) if (k[i] >= 2 / (n * pixelM) && k[i] <= 0.8 / (2 * pixelM) && p[i] > 0) fitIdx.push(i);
  const kf = Float64Array.from(fitIdx, (i) => k[i]);
  const pf = Float64Array.from(fitIdx, (i) => p[i]);
  const sig = Float64Array.from(fitIdx, (i) => LOG_SCATTER / Math.sqrt(Math.max(counts[i], 1)));
  const bgLin = background(kf, pf, sig);
  const resid = smooth3(pf.map((v, i) => Math.log(v) - Math.log(bgLin[i])));
  const search: number[] = [];
  for (let i = 0; i < kf.length; i++) if (kf[i] >= 1 / lamMax && kf[i] <= 1 / lamMin) search.push(i);
  if (search.length < 3) throw new Error("wavelength range holds fewer than 3 frequency bins for this patch");
  let iPeak = search[0];
  for (const i of search) if (resid[i] > resid[iPeak]) iPeak = i;
  const significance = resid[iPeak] / (sig[iPeak] / Math.sqrt(3));
  const kWhite = parabolaPeak(kf, resid, iPeak);
  const ratio = Math.exp(resid[iPeak]);

  const excess = smooth3(pf.map((v, i) => v - bgLin[i]));
  let j = search[0];
  for (const i of search) if (excess[i] > excess[j]) j = i;
  const peakK = parabolaPeak(kf, excess.map((v) => Math.log(Math.max(v, TINY))), j);
  const half = excess[j] / 2;
  let lo = j;
  let hi = j;
  while (lo > 0 && excess[lo - 1] > half) lo--;
  while (hi < kf.length - 1 && excess[hi + 1] > half) hi++;
  const widthRel = (kf[hi] - kf[lo]) / 2 / peakK;
  const [anisotropy, orientationDeg] = orientation(img, n, pixelM, kWhite, Math.max(widthRel, 0.1));
  const significant = significance >= minSignificance && ratio >= minRatio;
  return {
    result: {
      wavelengthM: significant ? 1 / kWhite : NaN,
      excessWavelengthM: significant ? 1 / peakK : NaN,
      peakK: kWhite,
      peakRatio: ratio,
      significance,
      widthRel,
      anisotropy,
      orientationDeg,
      significant,
    },
    spectrum,
    fitIndex: Int32Array.from(fitIdx),
    background: bgLin,
  };
}

export interface ReliefResult {
  rmsM: number;
  /** 2 sqrt(2) x RMS: crest-to-trough height of a sine with that RMS. */
  reliefM: number;
  p95p5M: number;
}

/** Height of the relief at one wavelength: the elevation band-passed within a factor of 2 of it. */
export function ringRelief(z: ArrayLike<number>, n: number, pixelM: number, wavelengthM: number): ReliefResult {
  check(z, n, pixelM);
  if (!(Number.isFinite(wavelengthM) && wavelengthM >= 4 * pixelM && wavelengthM <= (n * pixelM) / 3)) {
    throw new Error(`wavelength ${wavelengthM} m must lie between 4 pixels and a third of the patch`);
  }
  const re = detrend(z, n);
  const im = new Float64Array(n * n);
  fft2(re, im, n);
  const kf = fftfreq(n, pixelM);
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const kr = Math.hypot(kf[c], kf[r]);
      const u = kr > 0 ? Math.abs(Math.log2(kr * wavelengthM)) : 2;
      const g = u < 0.5 ? 1 : u < 1 ? Math.cos(Math.PI * (u - 0.5)) ** 2 : 0;
      re[r * n + c] *= g;
      im[r * n + c] *= g;
    }
  }
  fft2(re, im, n, true);
  const q = n / 4;
  const vals: number[] = [];
  for (let r = q; r < n - q; r++) for (let c = q; c < n - q; c++) vals.push(re[r * n + c]);
  const rms = Math.sqrt(vals.reduce((a, b) => a + b * b, 0) / vals.length);
  vals.sort((a, b) => a - b);
  const pct = (f: number) => {
    const x = f * (vals.length - 1);
    const i = Math.floor(x);
    return vals[i] + (vals[Math.min(i + 1, vals.length - 1)] - vals[i]) * (x - i);
  };
  return { rmsM: rms, reliefM: 2 * Math.SQRT2 * rms, p95p5M: pct(0.95) - pct(0.05) };
}
