import type { Backend } from "./classifier/model";

export type Source = { kind: "url"; url: string } | { kind: "file"; file: File; label?: File };

export interface RunRequest {
  type: "run";
  source: Source;
  /** Map scale in m/px; undefined = read it from the label, then the JP2 header. */
  mapScale?: number;
  modelUrl: string;
  backend: Backend;
  batchSize: number;
}

export type Stage = "header" | "download" | "decode" | "classify";
export type ScaleSource = "label" | "header" | "manual" | "default";

export interface Info {
  type: "info";
  width: number;
  height: number;
  levels: number;
  progression: string;
  reduce: number;
  mapScale: number;
  scaleSource: ScaleSource;
  fileBytes: number | null;
  fetchBytes: number;
  ranges: number;
  streamed: boolean;
  latitude?: number;
  longitude?: number;
  title?: string;
}

export type WorkerMessage =
  | { type: "progress"; stage: Stage; done: number; total: number }
  | Info
  | {
      type: "preview";
      width: number;
      height: number;
      step: number;
      rgba: Uint8ClampedArray;
      imageWidth: number;
      imageHeight: number;
      /** Metres per decoded pixel. */
      metresPerPixel: number;
    }
  | { type: "grid"; nx: number; ny: number; size: number; backend: Backend; workers: number }
  | { type: "scores"; start: number; scores: Float32Array }
  | { type: "done"; timings: Record<Stage, number>; mask: Uint8Array; coralTiles: number; dataTiles: number }
  | { type: "error"; message: string };
