import { useEffect, useRef, useState } from "react";

/**
 * Draws a classifier mask PNG (white = brain coral, one pixel per tile) as a
 * tinted, pixelated overlay. The mask covers whole tiles only, so it stops
 * short of the image's right and bottom edges by up to one tile.
 */
export function MaskOverlay({ src, color = [46, 230, 168] }: { src: string; color?: [number, number, number] }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [dims, setDims] = useState<[number, number] | null>(null);
  useEffect(() => {
    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (cancelled || !canvas.current) return;
      const c = canvas.current;
      c.width = img.naturalWidth;
      c.height = img.naturalHeight;
      const ctx = c.getContext("2d")!;
      ctx.drawImage(img, 0, 0);
      const data = ctx.getImageData(0, 0, c.width, c.height);
      for (let i = 0; i < data.data.length; i += 4) {
        const on = data.data[i] > 127;
        data.data.set(on ? [...color, 200] : [0, 0, 0, 0], i);
      }
      ctx.putImageData(data, 0, 0);
      setDims([img.naturalWidth, img.naturalHeight]);
    };
    img.src = src;
    return () => {
      cancelled = true;
    };
  }, [src, color]);
  const style = dims
    ? { width: `${(100 * dims[0]) / (dims[0] + 0.5)}%`, height: `${(100 * dims[1]) / (dims[1] + 0.5)}%` }
    : { display: "none" };
  return <canvas ref={canvas} className="mask-overlay" style={style} aria-hidden="true" />;
}
