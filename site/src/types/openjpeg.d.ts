declare module "@cornerstonejs/codec-openjpeg/decodewasmjs" {
  export interface FrameInfo {
    width: number;
    height: number;
    bitsPerSample: number;
    componentCount: number;
    isSigned: boolean;
  }
  export interface J2KDecoder {
    getEncodedBuffer(length: number): Uint8Array;
    getDecodedBuffer(): Uint8Array;
    readHeader(): void;
    decode(): void;
    decodeSubResolution(decodeLevel: number, decodeLayer: number): void;
    getFrameInfo(): FrameInfo;
    getNumDecompositions(): number;
    delete(): void;
  }
  export interface OpenJPEGModule {
    J2KDecoder: new () => J2KDecoder;
    HEAPU8: Uint8Array;
  }
  const factory: (opts?: { locateFile?: (path: string, prefix: string) => string }) => Promise<OpenJPEGModule>;
  export default factory;
}
