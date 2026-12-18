import { useCallback, useEffect, useRef, useState } from "react";
import type { Results } from "./data";
import { latLabel, lonLabel } from "./labels";

/** Point style per status code (searched, flagged, vetted no, maybe, yes). */
export const STATUS_STYLE = [
  { color: "rgba(214, 222, 235, 0.42)", r: 1.1 },
  { color: "#f6a54a", r: 2.4 },
  { color: "#ff6b6b", r: 3.2 },
  { color: "#ffd166", r: 3.2 },
  { color: "#2ee6a8", r: 3.6 },
];

interface View {
  lon: number;
  lat: number;
  /** CSS pixels per degree. */
  ppd: number;
}

interface Props {
  results: Results;
  visible: boolean[];
  selected: number | null;
  onSelect: (i: number | null) => void;
  basemap: string;
  /** When set, pan and zoom to this point. */
  focus?: { lon: number; lat: number; token: number } | null;
  /** Images drawn on top in a colour of their own (index into results, CSS colour). */
  tint?: { index: number[]; color: string[] } | null;
}

const MAX_PPD = 600;

function clampView(v: View, w: number, h: number): View {
  const minPpd = Math.max(w / 360, h / 180);
  const ppd = Math.min(MAX_PPD, Math.max(minPpd, v.ppd));
  const halfLon = w / 2 / ppd;
  const halfLat = h / 2 / ppd;
  return {
    ppd,
    lon: Math.min(180 - halfLon, Math.max(-180 + halfLon, v.lon)),
    lat: Math.min(90 - halfLat, Math.max(-90 + halfLat, v.lat)),
  };
}

export function MarsMap({ results, visible, selected, onSelect, basemap, focus, tint }: Props) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const image = useRef<HTMLImageElement | null>(null);
  const [size, setSize] = useState({ w: 800, h: 400 });
  const [view, setView] = useState<View>({ lon: 0, lat: 0, ppd: 1 });
  const [hover, setHover] = useState<{ i: number; x: number; y: number } | null>(null);
  const [ready, setReady] = useState(false);
  const pointers = useRef(new Map<number, { x: number; y: number }>());
  const drag = useRef<{ x: number; y: number; view: View; moved: boolean; pinch?: number } | null>(null);

  // Track the container size.
  useEffect(() => {
    const el = wrap.current!;
    const ro = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      setSize({ w: Math.max(200, width), h: Math.max(200, height) });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => setView((v) => clampView(v.ppd === 1 ? { lon: 0, lat: 15, ppd: 0 } : v, size.w, size.h)), [size]);

  useEffect(() => {
    const img = new Image();
    img.onload = () => {
      image.current = img;
      setReady(true);
    };
    img.src = basemap;
  }, [basemap]);

  useEffect(() => {
    if (!focus) return;
    setView((v) => clampView({ lon: focus.lon, lat: focus.lat, ppd: Math.max(v.ppd, 24) }, size.w, size.h));
  }, [focus, size]);

  const toScreen = useCallback(
    (lon: number, lat: number): [number, number] => [
      size.w / 2 + (lon - view.lon) * view.ppd,
      size.h / 2 - (lat - view.lat) * view.ppd,
    ],
    [size, view],
  );

  // Draw.
  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(size.w * dpr);
    c.height = Math.round(size.h * dpr);
    const ctx = c.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#07090d";
    ctx.fillRect(0, 0, size.w, size.h);
    const [x0, y0] = toScreen(-180, 90);
    if (image.current) {
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(image.current, x0, y0, 360 * view.ppd, 180 * view.ppd);
      ctx.fillStyle = "rgba(7, 9, 13, 0.12)";
      ctx.fillRect(x0, y0, 360 * view.ppd, 180 * view.ppd);
    }

    // Graticule every 30 degrees (10 when zoomed in).
    const step = view.ppd > 20 ? 10 : 30;
    ctx.strokeStyle = "rgba(255,255,255,0.10)";
    ctx.lineWidth = 1;
    ctx.fillStyle = "rgba(255,255,255,0.55)";
    ctx.font = "11px Inter, system-ui, sans-serif";
    ctx.beginPath();
    for (let lon = -180; lon <= 180; lon += step) {
      const [x] = toScreen(lon, 0);
      ctx.moveTo(x, y0);
      ctx.lineTo(x, y0 + 180 * view.ppd);
    }
    for (let lat = -90; lat <= 90; lat += step) {
      const [, y] = toScreen(0, lat);
      ctx.moveTo(x0, y);
      ctx.lineTo(x0 + 360 * view.ppd, y);
    }
    ctx.stroke();
    for (let lat = -90 + step; lat < 90; lat += step) {
      const [, y] = toScreen(0, lat);
      if (y > 12 && y < size.h - 4) ctx.fillText(latLabel(lat), 6, y - 3);
    }
    for (let lon = -180 + step; lon < 180; lon += step) {
      const [x] = toScreen(lon, 0);
      if (x > 30 && x < size.w - 30) ctx.fillText(lonLabel(lon), x + 3, size.h - 6);
    }

    // Points, lowest status first (the data is sorted that way).
    const zoomBoost = Math.min(2.2, Math.max(1, Math.sqrt(view.ppd / 4)));
    for (let s = 0; s < STATUS_STYLE.length; s++) {
      if (!visible[s]) continue;
      const { color, r } = STATUS_STYLE[s];
      const rad = r * zoomBoost;
      const path = new Path2D();
      for (let i = 0; i < results.count; i++) {
        if (results.status[i] !== s) continue;
        const [x, y] = toScreen(results.lon[i], results.lat[i]);
        if (x < -5 || y < -5 || x > size.w + 5 || y > size.h + 5) continue;
        if (s === 0) path.rect(x - rad, y - rad, rad * 2, rad * 2);
        else {
          path.moveTo(x + rad, y);
          path.arc(x, y, rad, 0, Math.PI * 2);
        }
      }
      ctx.fillStyle = color;
      ctx.fill(path);
      if (s >= 2) {
        ctx.strokeStyle = "rgba(7,9,13,0.85)";
        ctx.lineWidth = 0.8;
        ctx.stroke(path);
      }
    }

    if (tint) {
      const rad = 3.4 * zoomBoost;
      ctx.strokeStyle = "rgba(7,9,13,0.9)";
      ctx.lineWidth = 0.8;
      tint.index.forEach((i, k) => {
        const [x, y] = toScreen(results.lon[i], results.lat[i]);
        if (x < -5 || y < -5 || x > size.w + 5 || y > size.h + 5) return;
        ctx.beginPath();
        ctx.arc(x, y, rad, 0, Math.PI * 2);
        ctx.fillStyle = tint.color[k];
        ctx.fill();
        ctx.stroke();
      });
    }

    if (selected !== null && selected >= 0) {
      const [x, y] = toScreen(results.lon[selected], results.lat[selected]);
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x, y, 9, 0, Math.PI * 2);
      ctx.stroke();
      ctx.strokeStyle = "rgba(255,255,255,0.35)";
      ctx.beginPath();
      ctx.arc(x, y, 15, 0, Math.PI * 2);
      ctx.stroke();
    }
  }, [results, visible, selected, view, size, ready, toScreen, tint]);

  const pick = useCallback(
    (sx: number, sy: number): number | null => {
      let best: number | null = null;
      let bestScore = Infinity;
      for (let i = 0; i < results.count; i++) {
        const s = results.status[i];
        if (!visible[s]) continue;
        const [x, y] = toScreen(results.lon[i], results.lat[i]);
        const d = Math.hypot(x - sx, y - sy);
        if (d > 10) continue;
        const score = d - s * 3; // prefer checked and flagged images
        if (score < bestScore) {
          bestScore = score;
          best = i;
        }
      }
      return best;
    },
    [results, visible, toScreen],
  );

  const zoomAt = (sx: number, sy: number, factor: number) =>
    setView((v) => {
      const lon = v.lon + (sx - size.w / 2) / v.ppd;
      const lat = v.lat - (sy - size.h / 2) / v.ppd;
      const ppd = v.ppd * factor;
      return clampView({ ppd, lon: lon - (sx - size.w / 2) / ppd, lat: lat + (sy - size.h / 2) / ppd }, size.w, size.h);
    });

  const local = (e: { clientX: number; clientY: number }) => {
    const r = canvas.current!.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };

  return (
    <div className="map" ref={wrap}>
      <canvas
        ref={canvas}
        style={{ width: "100%", height: "100%" }}
        role="img"
        aria-label="Map of Mars with HiRISE images searched for brain coral"
        onWheel={(e) => {
          const p = local(e);
          zoomAt(p.x, p.y, Math.exp(-e.deltaY * 0.0015));
        }}
        onDoubleClick={(e) => {
          const p = local(e);
          zoomAt(p.x, p.y, 2);
        }}
        onPointerDown={(e) => {
          (e.target as Element).setPointerCapture(e.pointerId);
          const p = local(e);
          pointers.current.set(e.pointerId, p);
          if (pointers.current.size === 2) {
            const [a, b] = [...pointers.current.values()];
            drag.current = { x: p.x, y: p.y, view, moved: true, pinch: Math.hypot(a.x - b.x, a.y - b.y) };
          } else drag.current = { x: p.x, y: p.y, view, moved: false };
        }}
        onPointerMove={(e) => {
          const p = local(e);
          pointers.current.set(e.pointerId, p);
          const d = drag.current;
          if (d && pointers.current.size === 2 && d.pinch) {
            const [a, b] = [...pointers.current.values()];
            const dist = Math.hypot(a.x - b.x, a.y - b.y);
            setView(clampView({ ...d.view, ppd: (d.view.ppd * dist) / d.pinch }, size.w, size.h));
            return;
          }
          if (d) {
            const dx = p.x - d.x, dy = p.y - d.y;
            if (Math.abs(dx) + Math.abs(dy) > 3) d.moved = true;
            if (d.moved) {
              setView(clampView({ ...d.view, lon: d.view.lon - dx / d.view.ppd, lat: d.view.lat + dy / d.view.ppd }, size.w, size.h));
              setHover(null);
            }
            return;
          }
          const i = pick(p.x, p.y);
          setHover(i === null ? null : { i, x: p.x, y: p.y });
        }}
        onPointerUp={(e) => {
          pointers.current.delete(e.pointerId);
          const d = drag.current;
          if (pointers.current.size === 0) drag.current = null;
          if (d && !d.moved) {
            const p = local(e);
            onSelect(pick(p.x, p.y));
          }
        }}
        onPointerLeave={() => setHover(null)}
      />
      {hover && (
        <div className="tooltip" style={{ left: hover.x + 12, top: hover.y + 12 }}>
          <strong>{results.id[hover.i]}</strong>
          <span>{results.title[hover.i]}</span>
        </div>
      )}
      <div className="zoom">
        <button aria-label="Zoom in" onClick={() => zoomAt(size.w / 2, size.h / 2, 2)}>+</button>
        <button aria-label="Zoom out" onClick={() => zoomAt(size.w / 2, size.h / 2, 0.5)}>−</button>
        <button aria-label="Reset view" onClick={() => setView(clampView({ lon: 0, lat: 15, ppd: 0 }, size.w, size.h))}>⟲</button>
      </div>
    </div>
  );
}
