/** Choose a scale bar: 100 m when it is wide enough to read, else a longer round length. */
export const BAR_LENGTHS_M = [100, 200, 500, 1000, 2000, 5000, 10000];

export interface Bar {
  metres: number;
  px: number;
  label: string;
}

export function chooseScaleBar(metresPerScreenPx: number, minPx = 48): Bar | null {
  if (!(metresPerScreenPx > 0) || !Number.isFinite(metresPerScreenPx)) return null;
  for (const metres of BAR_LENGTHS_M) {
    const px = metres / metresPerScreenPx;
    if (px >= minPx) return { metres, px, label: metres >= 1000 ? `${metres / 1000} km` : `${metres} m` };
  }
  return null;
}
