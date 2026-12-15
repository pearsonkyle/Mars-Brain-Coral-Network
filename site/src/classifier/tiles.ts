/** Tiling, mask clean-up and preview rendering. Mirrors eval_classifier.py. */

export interface Grid {
  nx: number;
  ny: number;
  size: number;
}

/** Non-overlapping tiles, like skimage view_as_windows(img, size, step=size). */
export function tileGrid(width: number, height: number, size: number): Grid {
  return { nx: Math.floor(width / size), ny: Math.floor(height / size), size };
}

/** Copy tiles [start, start + count) (row-major over the grid) into ``out`` as float32. */
export function extractTiles(
  pixels: Uint16Array,
  width: number,
  grid: Grid,
  start: number,
  count: number,
  out: Float32Array,
): void {
  const { nx, size } = grid;
  const area = size * size;
  if (out.length < count * area) throw new Error("output buffer too small");
  for (let t = 0; t < count; t++) {
    const tile = start + t;
    const x0 = (tile % nx) * size;
    const y0 = Math.floor(tile / nx) * size;
    for (let row = 0; row < size; row++) {
      const src = (y0 + row) * width + x0;
      const dst = t * area + row * size;
      for (let col = 0; col < size; col++) out[dst + col] = pixels[src + col];
    }
  }
}

/** Brain coral where column 0 beats column 1 (argmax == 0). */
export function coralMask(scores: Float32Array, nTiles: number): Uint8Array {
  const mask = new Uint8Array(nTiles);
  for (let i = 0; i < nTiles; i++) mask[i] = scores[2 * i] > scores[2 * i + 1] ? 1 : 0;
  return mask;
}

/** Drop tiles with no 8-connected neighbour (eval_classifier removes groups smaller than 2). */
export function removeIsolated(mask: Uint8Array, nx: number, ny: number): Uint8Array {
  const out = mask.slice();
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      if (!mask[y * nx + x]) continue;
      let neighbour = false;
      for (let dy = -1; dy <= 1 && !neighbour; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (!dx && !dy) continue;
          const yy = y + dy, xx = x + dx;
          if (yy >= 0 && yy < ny && xx >= 0 && xx < nx && mask[yy * nx + xx]) {
            neighbour = true;
            break;
          }
        }
      }
      if (!neighbour) out[y * nx + x] = 0;
    }
  }
  return out;
}

export interface Preview {
  width: number;
  height: number;
  step: number;
  rgba: Uint8ClampedArray;
}

/** A downsampled, contrast-stretched greyscale preview no larger than ``maxDim``. */
export function makePreview(pixels: Uint16Array, width: number, height: number, maxDim = 4096): Preview {
  const step = Math.max(1, Math.ceil(Math.max(width, height) / maxDim));
  const pw = Math.floor(width / step), ph = Math.floor(height / step);
  const hist = new Uint32Array(65536);
  let n = 0;
  for (let y = 0; y < ph; y += 4) {
    for (let x = 0; x < pw; x += 4) {
      const v = pixels[y * step * width + x * step];
      if (v) {
        hist[v]++;
        n++;
      }
    }
  }
  const pct = (q: number) => {
    let acc = 0;
    for (let v = 0; v < hist.length; v++) {
      acc += hist[v];
      if (acc >= q * n) return v;
    }
    return 65535;
  };
  const lo = n ? pct(0.005) : 0;
  const hi = n ? Math.max(lo + 1, pct(0.995)) : 1;
  const scale = 255 / (hi - lo);
  const rgba = new Uint8ClampedArray(pw * ph * 4);
  for (let y = 0; y < ph; y++) {
    for (let x = 0; x < pw; x++) {
      const v = pixels[y * step * width + x * step];
      const g = v ? (v - lo) * scale : 0;
      const o = (y * pw + x) * 4;
      rgba[o] = rgba[o + 1] = rgba[o + 2] = g;
      rgba[o + 3] = 255;
    }
  }
  return { width: pw, height: ph, step, rgba };
}
