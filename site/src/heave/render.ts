/** Draws the ground as seen from above: soil brown, stones grey, lit from the upper left. */
import { boxMean, type HeaveState } from "./model";

const SOIL = [112, 74, 48];
const STONE = [214, 208, 198];

export function paint(state: HeaveState, rgba: Uint8ClampedArray, scratch: { z: Float32Array; tmp: Float32Array }): void {
  const { nx, ny, hMax } = state.params;
  const z = boxMean(state.count, nx, ny, 1, scratch.tmp, scratch.z);
  for (let j = 0; j < ny; j++) {
    const up = ((j - 1 + ny) % ny) * nx;
    for (let i = 0; i < nx; i++) {
      const c = j * nx + i;
      const t = Math.min(1, state.count[c] / (0.6 * hMax));
      const left = j * nx + ((i - 1 + nx) % nx);
      const shade = Math.max(0.55, Math.min(1.35, 1 + (0.9 * (2 * z[c] - z[left] - z[up + i])) / hMax));
      const o = 4 * c;
      for (let k = 0; k < 3; k++) rgba[o + k] = (SOIL[k] + (STONE[k] - SOIL[k]) * t) * shade;
      rgba[o + 3] = 255;
    }
  }
}
