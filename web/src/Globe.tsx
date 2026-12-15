import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useLoader } from "@react-three/fiber";
import { useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { COLORS } from "./colors";
import { latLonToVector, segmentToTheta, type DetectionPoint, type Segment } from "./data";

const DEG = Math.PI / 180;

export interface Layers {
  ice: boolean;
  brine: boolean;
  band: boolean;
  confirmed: boolean;
  candidates: boolean;
}

interface GlobeProps {
  obliquity: number;
  ice: Segment[];
  brine: Segment[];
  points: DetectionPoint[];
  band: Segment;
  layers: Layers;
  spinning: boolean;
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

function Shells({ segments, radius, color, opacity }: { segments: Segment[]; radius: number; color: string; opacity: number }) {
  return (
    <>
      {segments.map((seg) => {
        // Each latitude sample stands for a 1° cell, so draw half a degree past each end.
        const { start, length } = segmentToTheta([Math.max(-90, seg[0] - 0.5), Math.min(90, seg[1] + 0.5)]);
        return (
          <mesh key={`${seg[0]}-${seg[1]}`}>
            <sphereGeometry args={[radius, 128, 24, 0, Math.PI * 2, start, length]} />
            <meshBasicMaterial color={color} transparent opacity={opacity} depthWrite={false} />
          </mesh>
        );
      })}
    </>
  );
}

function LatitudeRing({ lat, color }: { lat: number; color: string }) {
  const r = Math.cos(lat * DEG) * 1.02;
  return (
    <mesh position={[0, Math.sin(lat * DEG) * 1.02, 0]} rotation={[Math.PI / 2, 0, 0]}>
      <torusGeometry args={[r, 0.004, 8, 160]} />
      <meshBasicMaterial color={color} />
    </mesh>
  );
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

function Planet({ obliquity, ice, brine, points, band, layers, spinning }: GlobeProps) {
  const spin = useRef<THREE.Group>(null);
  useFrame((_, dt) => {
    if (spinning && spin.current) spin.current.rotation.y += dt * 0.12;
  });
  const confirmed = useMemo(() => points.filter((p) => p.kind === "confirmed"), [points]);
  const candidates = useMemo(() => points.filter((p) => p.kind === "candidate"), [points]);
  return (
    // Tilt the spin axis away from the orbit normal (+y) toward the sun (+x).
    <group rotation={[0, 0, -obliquity * DEG]}>
      <SpinAxis />
      <group ref={spin}>
        <Surface />
        {layers.ice && <Shells segments={ice} radius={1.004} color={COLORS.ice} opacity={0.38} />}
        {layers.brine && <Shells segments={brine} radius={1.005} color={COLORS.brine} opacity={0.62} />}
        {layers.candidates && <Points points={candidates} size={0.0055} color={COLORS.candidate} />}
        {layers.confirmed && <Points points={confirmed} size={0.009} color={COLORS.confirmed} />}
      </group>
      {layers.band && band.map((lat) => <LatitudeRing key={lat} lat={lat} color={COLORS.band} />)}
    </group>
  );
}

export function Globe(props: GlobeProps) {
  return (
    <Canvas camera={{ position: [2.0, 1.0, 2.4], fov: 40 }} dpr={[1, 2]}>
      <color attach="background" args={[COLORS.surface]} />
      <ambientLight intensity={0.55} />
      <directionalLight position={[5, 0, 0]} intensity={2.2} />
      <Planet {...props} />
      <OrbitControls enablePan={false} minDistance={1.6} maxDistance={6} />
    </Canvas>
  );
}
