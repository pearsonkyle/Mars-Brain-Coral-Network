/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// HiRISE only sends CORS headers for pds-imaging.jpl.nasa.gov, so the dev
// server proxies it (range requests pass through). For a deployed site use
// proxy/cloudflare-worker.js or any proxy that forwards Range headers.
const hirise = {
  target: "https://hirise-pds.lpl.arizona.edu",
  changeOrigin: true,
  rewrite: (p: string) => p.replace(/^\/hirise-pds/, ""),
};

// Cross-origin isolation lets ONNX Runtime use several WASM threads.
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  base: "./",
  plugins: [react()],
  server: { proxy: { "/hirise-pds": hirise }, headers: isolation },
  preview: { proxy: { "/hirise-pds": hirise }, headers: isolation },
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  worker: { format: "es" },
  build: { chunkSizeWarningLimit: 1500 },
  test: { environment: "node", testTimeout: 30000 },
});
