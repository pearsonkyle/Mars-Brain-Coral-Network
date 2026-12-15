import openjpegFactory, { type OpenJPEGModule } from "@cornerstonejs/codec-openjpeg/decodewasmjs";

export interface DecodedImage {
  width: number;
  height: number;
  bitsPerSample: number;
  /** Row-major, one component. */
  pixels: Uint16Array;
}

/**
 * Decode a JPEG 2000 codestream (or JP2 file) with OpenJPEG compiled to WASM,
 * dropping ``reduce`` resolution levels. Each call gets a fresh WASM module so
 * its (large) heap is freed when the call returns.
 */
export async function decodeJ2k(
  data: Uint8Array,
  reduce: number,
  locateWasm?: string,
): Promise<DecodedImage> {
  let mod: OpenJPEGModule | null = await openjpegFactory(
    locateWasm ? { locateFile: (p) => (p.endsWith(".wasm") ? locateWasm : p) } : undefined,
  );
  const decoder = new mod.J2KDecoder();
  try {
    decoder.getEncodedBuffer(data.length).set(data);
    decoder.decodeSubResolution(reduce, 0);
    const info = decoder.getFrameInfo();
    if (info.componentCount !== 1) throw new Error(`expected one component, got ${info.componentCount}`);
    if (info.bitsPerSample > 16 || info.isSigned) throw new Error("expected unsigned samples of 16 bits or fewer");
    const s = 2 ** reduce;
    const width = Math.ceil(info.width / s);
    const height = Math.ceil(info.height / s);
    const raw = decoder.getDecodedBuffer();
    const bytesPer = info.bitsPerSample > 8 ? 2 : 1;
    if (raw.length !== width * height * bytesPer) {
      throw new Error(`decoded ${raw.length} bytes, expected ${width}x${height}x${bytesPer}`);
    }
    const pixels = new Uint16Array(width * height);
    if (bytesPer === 2) pixels.set(new Uint16Array(raw.buffer, raw.byteOffset, width * height));
    else pixels.set(raw);
    return { width, height, bitsPerSample: info.bitsPerSample, pixels };
  } finally {
    decoder.delete();
    mod = null;
  }
}
