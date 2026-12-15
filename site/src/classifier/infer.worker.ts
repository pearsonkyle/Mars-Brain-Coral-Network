/// <reference lib="webworker" />
import { loadClassifier, type Backend, type Classifier } from "./model";

export type InferRequest =
  | { type: "init"; modelUrl: string; backend: Backend; threads: number }
  | { type: "run"; id: number; tiles: Float32Array; count: number };

export type InferReply =
  | { type: "ready"; backend: Backend; size: number }
  | { type: "scores"; id: number; scores: Float32Array }
  | { type: "error"; message: string };

let model: Classifier | null = null;
const reply = (m: InferReply, transfer: Transferable[] = []) => self.postMessage(m, transfer);

// ONNX Runtime's WASM threads load this bundle as "em-pthread" workers with
// their own message handler; leave those alone.
if (self.name !== "em-pthread") {
  self.addEventListener("message", async (e: MessageEvent<InferRequest>) => {
    const m = e.data;
    try {
      if (m.type === "init") {
        model = await loadClassifier(m.modelUrl, m.backend, m.threads);
        reply({ type: "ready", backend: model.backend, size: model.info.size });
      } else if (m.type === "run") {
        if (!model) throw new Error("model not loaded");
        const scores = (await model.run(m.tiles, m.count)).slice(0, m.count * 2);
        reply({ type: "scores", id: m.id, scores }, [scores.buffer]);
      }
    } catch (err) {
      reply({ type: "error", message: err instanceof Error ? err.message : String(err) });
    }
  });
}
