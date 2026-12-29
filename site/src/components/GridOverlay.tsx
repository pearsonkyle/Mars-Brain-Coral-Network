import { useEffect, useRef, useState } from "react";

const UP = 8; // canvas pixels per cell, so outlines stay thin

/** Read a grey PNG into a grid of bytes (the red channel). */
export function usePngGrid(src: string | null): { w: number; h: number; v: Uint8Array } | null {
  const [grid, setGrid] = useState<{ w: number; h: number; v: Uint8Array } | null>(null);
  useEffect(() => {
    setGrid(null);
    if (!src) return;
    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (cancelled) return;
      const c = document.createElement("canvas");
      c.width = img.naturalWidth;
      c.height = img.naturalHeight;
      const ctx = c.getContext("2d")!;
      ctx.drawImage(img, 0, 0);
      const px = ctx.getImageData(0, 0, c.width, c.height).data;
      const v = new Uint8Array(c.width * c.height);
      for (let i = 0; i < v.length; i++) v[i] = px[4 * i];
      setGrid({ w: c.width, h: c.height, v });
    };
    img.src = src;
    return () => {
      cancelled = true;
    };
  }, [src]);
  return grid;
}

/** Read a mask PNG (white = brain coral, one pixel per tile) into a grid. */
export function useMaskGrid(src: string | null): { w: number; h: number; on: Uint8Array } | null {
  const [grid, setGrid] = useState<{ w: number; h: number; on: Uint8Array } | null>(null);
  useEffect(() => {
    setGrid(null);
    if (!src) return;
    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (cancelled) return;
      const c = document.createElement("canvas");
      c.width = img.naturalWidth;
      c.height = img.naturalHeight;
      const ctx = c.getContext("2d")!;
      ctx.drawImage(img, 0, 0);
      const px = ctx.getImageData(0, 0, c.width, c.height).data;
      const on = new Uint8Array(c.width * c.height);
      for (let i = 0; i < on.length; i++) on[i] = px[4 * i] > 127 ? 1 : 0;
      setGrid({ w: c.width, h: c.height, on });
    };
    img.src = src;
    return () => {
      cancelled = true;
    };
  }, [src]);
  return grid;
}

/**
 * Colour each cell of a w x h grid (null = transparent) and outline the cells where ``outline`` is set.
 * Sized like MaskOverlay: the grid covers whole tiles, so it stops short of the image's edges by under a tile.
 */
export function GridCanvas({
  w, h, color, outline, alpha = 210, overlay = true, sizeAs,
}: {
  w: number;
  h: number;
  color: (i: number) => [number, number, number] | null;
  outline?: Uint8Array | null;
  alpha?: number;
  overlay?: boolean;
  /** Size the overlay as a grid of this many tiles (w, h) would be, for sub-tile grids. */
  sizeAs?: [number, number];
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    c.width = w * UP;
    c.height = h * UP;
    const ctx = c.getContext("2d")!;
    ctx.clearRect(0, 0, c.width, c.height);
    for (let r = 0; r < h; r++) {
      for (let q = 0; q < w; q++) {
        const rgb = color(r * w + q);
        if (!rgb) continue;
        ctx.fillStyle = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha / 255})`;
        ctx.fillRect(q * UP, r * UP, UP, UP);
      }
    }
    if (outline) {
      ctx.strokeStyle = "rgba(255,255,255,0.95)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      const at = (r: number, q: number) => r >= 0 && r < h && q >= 0 && q < w && outline[r * w + q] === 1;
      for (let r = 0; r < h; r++) {
        for (let q = 0; q < w; q++) {
          if (!at(r, q)) continue;
          if (!at(r - 1, q)) { ctx.moveTo(q * UP, r * UP); ctx.lineTo((q + 1) * UP, r * UP); }
          if (!at(r + 1, q)) { ctx.moveTo(q * UP, (r + 1) * UP); ctx.lineTo((q + 1) * UP, (r + 1) * UP); }
          if (!at(r, q - 1)) { ctx.moveTo(q * UP, r * UP); ctx.lineTo(q * UP, (r + 1) * UP); }
          if (!at(r, q + 1)) { ctx.moveTo((q + 1) * UP, r * UP); ctx.lineTo((q + 1) * UP, (r + 1) * UP); }
        }
      }
      ctx.stroke();
    }
  }, [w, h, color, outline, alpha]);
  const [sw, sh] = sizeAs ?? [w, h];
  const style = overlay
    ? { width: `${(100 * sw) / (sw + 0.5)}%`, height: `${(100 * sh) / (sh + 0.5)}%` }
    : { width: "100%", aspectRatio: `${w} / ${h}` };
  return <canvas ref={ref} className={overlay ? "mask-overlay" : "grid-panel"} style={style} aria-hidden="true" />;
}
