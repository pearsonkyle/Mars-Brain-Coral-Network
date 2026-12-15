import * as ort from "onnxruntime-web";
import ortWasm from "onnxruntime-web/ort-wasm-simd-threaded.jsep.wasm?url";

export type Backend = "webgpu" | "wasm";

export interface ModelInfo {
  size: number;
  rlevel: number;
  classes: string[];
  input: string;
  output: string;
}

export interface Classifier {
  info: ModelInfo;
  backend: Backend;
  /** Scores (N, 2) for ``count`` tiles packed in ``tiles``. */
  run(tiles: Float32Array, count: number): Promise<Float32Array>;
  release(): Promise<void>;
}

/**
 * Load the ONNX classifier, trying WebGPU first when asked and falling back to
 * WASM. ``threads`` > 1 needs a cross-origin isolated page (COOP/COEP headers),
 * which GitHub Pages can't send; there we run several single-threaded copies
 * in a pool of workers instead (see inferPool.ts).
 */
export async function loadClassifier(modelUrl: string, prefer: Backend, threads = 1): Promise<Classifier> {
  ort.env.wasm.wasmPaths = { wasm: ortWasm };
  const isolated = typeof crossOriginIsolated !== "undefined" && crossOriginIsolated;
  ort.env.wasm.numThreads = isolated ? Math.max(1, threads) : 1;

  const info = (await (await fetch(modelUrl.replace(/\.onnx$/, ".json"))).json()) as ModelInfo;
  const model = new Uint8Array(await (await fetch(modelUrl)).arrayBuffer());
  const order: Backend[] = prefer === "webgpu" && "gpu" in navigator ? ["webgpu", "wasm"] : ["wasm"];
  let lastError: unknown;
  for (const backend of order) {
    try {
      const session = await ort.InferenceSession.create(model, { executionProviders: [backend] });
      return {
        info,
        backend,
        async run(tiles, count) {
          const { size } = info;
          const input = new ort.Tensor("float32", tiles.subarray(0, count * size * size), [count, size, size]);
          const result = await session.run({ [info.input]: input });
          const out = result[info.output];
          const data = (await out.getData()) as Float32Array;
          input.dispose();
          out.dispose();
          return data;
        },
        release: () => session.release(),
      };
    } catch (e) {
      lastError = e;
    }
  }
  throw lastError;
}
