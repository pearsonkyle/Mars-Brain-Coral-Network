import type { Backend } from "./classifier/model";

export type Source = { kind: "url"; url: string } | { kind: "file"; file: File; label?: File };

export interface RunRequest {
  type: "run";
  source: Source;
  /** Map scale in m/px; undefined = read it from the PDS label. */
  mapScale?: number;
  modelUrl: string;
  backend: Backend;
  batchSize: number;
}

export type Stage = "header" | "download" | "decode" | "classify";

export type WorkerMessage =
  | { type: "progress"; stage: Stage; done: number; total: number }
  | {
      type: "info";
      width: number;
      height: number;
      levels: number;
      progression: string;
      reduce: number;
      mapScale: number;
      fileBytes: number | null;
      fetchBytes: number;
      ranges: number;
      streamed: boolean;
      latitude?: number;
      longitude?: number;
      title?: string;
    }
  | { type: "preview"; width: number; height: number; step: number; rgba: Uint8ClampedArray; imageWidth: number; imageHeight: number }
  | { type: "grid"; nx: number; ny: number; size: number; backend: Backend }
  | { type: "scores"; start: number; scores: Float32Array }
  | { type: "done"; timings: Record<Stage, number>; mask: Uint8Array; coralTiles: number; dataTiles: number }
  | { type: "error"; message: string };
