import { Line, OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useLoader } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { COLORS, CYCLE_RAMP_MAX, rampAt, type Ramp } from "./colors";
import { cycleColor, cyclesOf, decodeState, hasIce, latLonToVector, type Band, type DetectionPoint, type MapLayer } from "./data";

const DEG = Math.PI / 180;
const ROWS = 180;

export interface Layers {
  ice: boolean;
  cycles: boolean;
  bands: boolean;
  confirmed: boolean;
  candidates: boolean;
}

interface GlobeProps {
  obliquity: number;
  /** State codes per model latitude (see decodeState). */
  codes: Uint8Array | null;
  lat: number[];
  points: DetectionPoint[];
  bands: Band[];
  layers: Layers;
  spinning: boolean;
  /** Even lighting for figures, instead of sunlight from one side. */
  flatLight?: boolean;
  /** A static latitude–longitude map shown in place of the climate shading. */
  map?: { layer: MapLayer; ramp: Ramp; cols: number; rows: number } | null;
}

function Surface() {
  const tex = useLoader(THREE.TextureLoader, "textures/mola.jpg");
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return (
    <mesh>
      <sphereGeometry args={[1, 128, 64]} />
      <meshStandardMaterial map={tex} color={COLORS.marsTint} roughness={1} metalness={0} />
    </mesh>
  );
}

const hex = (c: string): [number, number, number] => {
  const n = parseInt(c.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
};

/** Fill a 1 x 180 texture, one row per degree of latitude from the south pole, with the ice state. */
function paintState(data: Uint8Array, codes: Uint8Array | null, lat: number[], layers: Layers) {
  const ice = hex(COLORS.ice);
  const gap = hex(COLORS.unmodelled);
  for (let row = 0; row < ROWS; row++) {
    const centre = -90 + row + 0.5;
    let best = -1;
    lat.forEach((l, i) => {
      if (Math.abs(l - centre) <= 0.6 && (best < 0 || Math.abs(l - centre) < Math.abs(lat[best] - centre))) best = i;
    });
    let rgba: [number, number, number, number] = [0, 0, 0, 0];
    if (best < 0) rgba = [...gap, 110];
    else if (codes) {
      const code = codes[best];
      const n = cyclesOf(code);
      if (n > 0 && layers.cycles) rgba = [...cycleColor(n, CYCLE_RAMP_MAX), 200];
      else if (hasIce(code) && layers.ice) rgba = [...ice, 105];
    }
    data.set(rgba, row * 4);
  }
}

function StateLayer({ codes, lat, layers }: { codes: Uint8Array | null; lat: number[]; layers: Layers }) {
  const texture = useMemo(() => {
    const t = new THREE.DataTexture(new Uint8Array(ROWS * 4), 1, ROWS, THREE.RGBAFormat);
    t.magFilter = THREE.NearestFilter;
    t.minFilter = THREE.NearestFilter;
    t.colorSpace = THREE.SRGBColorSpace;
    return t;
  }, []);
  useEffect(() => () => texture.dispose(), [texture]);
  useLayoutEffect(() => {
    paintState(texture.image.data as Uint8Array, codes, lat, layers);
    texture.needsUpdate = true;
  }, [texture, codes, lat, layers]);
  return (
    <mesh>
      <sphereGeometry args={[1.004, 128, ROWS]} />
      <meshBasicMaterial map={texture} transparent depthWrite={false} />
    </mesh>
  );
}

/** Equirectangular map (rows north to south, columns from 180°W) as a texture over the globe. */
function MapTexture({ layer, ramp, cols, rows }: { layer: MapLayer; ramp: Ramp; cols: number; rows: number }) {
  const texture = useMemo(() => {
    const bytes = decodeState(layer.data);
    const data = new Uint8Array(cols * rows * 4);
    for (let r = 0; r < rows; r++) {
      const src = (rows - 1 - r) * cols; // texture row 0 is the south pole
      for (let c = 0; c < cols; c++) {
        const b = bytes[src + c];
        if (b === 0) continue;
        data.set([...rampAt(ramp, (b - 1) / 254), 215], (r * cols + c) * 4);
      }
    }
    const t = new THREE.DataTexture(data, cols, rows, THREE.RGBAFormat);
    t.colorSpace = THREE.SRGBColorSpace;
    t.magFilter = THREE.LinearFilter;
    t.needsUpdate = true;
    return t;
  }, [layer, ramp, cols, rows]);
  useEffect(() => () => texture.dispose(), [texture]);
  return (
    <mesh>
      <sphereGeometry args={[1.004, 128, 64]} />
      <meshBasicMaterial map={texture} transparent depthWrite={false} />
    </mesh>
  );
}

function LatitudeRing({ lat, opacity }: { lat: number; opacity: number }) {
  const points = useMemo(() => {
    const r = Math.cos(lat * DEG) * 1.012;
    const y = Math.sin(lat * DEG) * 1.012;
    return Array.from({ length: 181 }, (_, i) => {
      const a = (i / 180) * 2 * Math.PI;
      return new THREE.Vector3(Math.cos(a) * r, y, Math.sin(a) * r);
    });
  }, [lat]);
  return <Line points={points} color={COLORS.band} lineWidth={1.6} dashed dashSize={0.03} gapSize={0.018} transparent opacity={opacity} />;
}

function Points({ points, size, color }: { points: DetectionPoint[]; size: number; color: string }) {
  const ref = useRef<THREE.InstancedMesh>(null);
  useLayoutEffect(() => {
    const mesh = ref.current;
    if (!mesh) return;
    const m = new THREE.Matrix4();
    points.forEach((p, i) => {
      m.makeTranslation(...latLonToVector(p.lat, p.lon, 1.008));
      mesh.setMatrixAt(i, m);
    });
    mesh.instanceMatrix.needsUpdate = true;
  }, [points]);
  if (!points.length) return null;
  return (
    <instancedMesh ref={ref} args={[undefined, undefined, points.length]} key={points.length}>
      <sphereGeometry args={[size, 8, 6]} />
      <meshBasicMaterial color={color} />
    </instancedMesh>
  );
}

function SpinAxis() {
  return (
    <mesh>
      <cylinderGeometry args={[0.004, 0.004, 2.7, 8]} />
      <meshBasicMaterial color={COLORS.axis} transparent opacity={0.7} />
    </mesh>
  );
}

function Planet({ obliquity, codes, lat, points, bands, layers, spinning, map }: GlobeProps) {
  const spin = useRef<THREE.Group>(null);
  useFrame((_, dt) => {
    if (spinning && spin.current) spin.current.rotation.y += dt * 0.12;
  });
  const confirmed = useMemo(() => points.filter((p) => p.kind === "confirmed"), [points]);
  const candidates = useMemo(() => points.filter((p) => p.kind === "candidate" && !p.weak), [points]);
  const weak = useMemo(() => points.filter((p) => p.kind === "candidate" && p.weak), [points]);
  return (
    // Tilt the spin axis away from the orbit normal (+y) toward the sun (+x).
    <group rotation={[0, 0, -obliquity * DEG]}>
      <SpinAxis />
      <group ref={spin}>
        <Surface />
        {map ? <MapTexture {...map} /> : <StateLayer codes={codes} lat={lat} layers={layers} />}
        {layers.candidates && <Points points={weak} size={0.0035} color={COLORS.candidateWeak} />}
        {layers.candidates && <Points points={candidates} size={0.0055} color={COLORS.candidate} />}
        {layers.confirmed && <Points points={confirmed} size={0.009} color={COLORS.confirmed} />}
      </group>
      {layers.bands &&
        bands.flatMap((b) =>
          b.range.map((l) => <LatitudeRing key={`${b.name}-${l}`} lat={l} opacity={b.name === "north" ? 0.95 : 0.7} />),
        )}
    </group>
  );
}

export function Globe(props: GlobeProps) {
  return (
    <Canvas camera={{ position: [2.4, 0.3, 2.3], fov: 40 }} dpr={[1, 2]} gl={{ preserveDrawingBuffer: true }}>
      <color attach="background" args={[COLORS.surface]} />
      <ambientLight intensity={props.flatLight ? 1.7 : 0.6} />
      <directionalLight position={[5, 0, 0]} intensity={props.flatLight ? 0.5 : 2.2} />
      <Planet {...props} />
      <OrbitControls enablePan={false} minDistance={1.6} maxDistance={6} />
    </Canvas>
  );
}
