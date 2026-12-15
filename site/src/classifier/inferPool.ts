import type { Backend } from "./model";
import type { InferReply, InferRequest } from "./infer.worker";

/**
 * Several inference workers, each with its own ONNX Runtime session. Without
 * cross-origin isolation ONNX Runtime can only use one WASM thread, so this is
 * how we use more than one core on a static host such as GitHub Pages.
 */
export class InferPool {
  private constructor(
    private readonly workers: Worker[],
    readonly backend: Backend,
    readonly tileSize: number,
  ) {}

  static workerCount(backend: Backend): { workers: number; threads: number } {
    const cores = Math.max(1, (typeof navigator !== "undefined" && navigator.hardwareConcurrency) || 4);
    const isolated = typeof crossOriginIsolated !== "undefined" && crossOriginIsolated;
    if (backend === "webgpu") return { workers: 1, threads: 1 };
    if (isolated) return { workers: 1, threads: Math.min(8, cores) };
    return { workers: Math.min(4, Math.max(1, cores - 1)), threads: 1 };
  }

  static async create(modelUrl: string, backend: Backend): Promise<InferPool> {
    const { workers: n, threads } = InferPool.workerCount(backend);
    const workers = Array.from(
      { length: n },
      () => new Worker(new URL("./infer.worker.ts", import.meta.url), { type: "module", name: "infer" }),
    );
    const ready = await Promise.all(
      workers.map(
        (w) =>
          new Promise<Extract<InferReply, { type: "ready" }>>((resolve, reject) => {
            w.onmessage = (e: MessageEvent<InferReply>) =>
              e.data.type === "ready" ? resolve(e.data) : reject(new Error(e.data.type === "error" ? e.data.message : "bad reply"));
            w.onerror = (e) => reject(new Error(e.message || "inference worker failed"));
            w.postMessage({ type: "init", modelUrl, backend, threads } satisfies InferRequest);
          }),
      ),
    );
    return new InferPool(workers, ready[0].backend, ready[0].size);
  }

  get size(): number {
    return this.workers.length;
  }

  /**
   * Classify ``total`` tiles. ``fill(start, count, out)`` writes tiles into a
   * batch buffer; ``onScores`` gets each batch's scores as it finishes, in any order.
   */
  async classify(
    total: number,
    batchSize: number,
    fill: (start: number, count: number, out: Float32Array) => void,
    onScores: (start: number, scores: Float32Array) => void,
  ): Promise<void> {
    const area = this.tileSize * this.tileSize;
    let next = 0;
    let nextId = 0;
    const run = (w: Worker) =>
      new Promise<void>((resolve, reject) => {
        const pending = new Map<number, number>();
        const send = () => {
          // Keep two batches in flight per worker so it never waits on us.
          while (pending.size < 2 && next < total) {
            const start = next;
            const count = Math.min(batchSize, total - start);
            next += count;
            const tiles = new Float32Array(count * area);
            fill(start, count, tiles);
            const id = nextId++;
            pending.set(id, start);
            w.postMessage({ type: "run", id, tiles, count } satisfies InferRequest, [tiles.buffer]);
          }
          if (!pending.size) resolve();
        };
        w.onmessage = (e: MessageEvent<InferReply>) => {
          const m = e.data;
          if (m.type === "error") return reject(new Error(m.message));
          if (m.type !== "scores") return;
          const start = pending.get(m.id)!;
          pending.delete(m.id);
          onScores(start, m.scores);
          send();
        };
        w.onerror = (e) => reject(new Error(e.message || "inference worker failed"));
        send();
      });
    await Promise.all(this.workers.map(run));
  }

  terminate(): void {
    this.workers.forEach((w) => w.terminate());
  }
}
