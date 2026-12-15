import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { fileSource, readLayout, splitRangeResponse } from "./rangeSource";

const enc = new TextEncoder();
const text = (u: Uint8Array) => new TextDecoder().decode(u);

describe("splitRangeResponse", () => {
  it("splits multipart/byteranges bodies", () => {
    const body = enc.encode(
      "--XYZ\r\nContent-Type: image/jp2\r\nContent-Range: bytes 0-3/100\r\n\r\nabcd\r\n" +
        "--XYZ\r\nContent-Type: image/jp2\r\nContent-Range: bytes 10-11/100\r\n\r\nkl\r\n--XYZ--\r\n",
    );
    const parts = splitRangeResponse(206, "multipart/byteranges; boundary=XYZ", body, [[0, 4], [10, 12]]);
    expect(parts.map(text)).toEqual(["abcd", "kl"]);
  });

  it("handles a quoted boundary and parts out of order", () => {
    const body = enc.encode(
      "--b\r\nContent-Range: bytes 10-11/100\r\n\r\nkl\r\n--b\r\nContent-Range: bytes 0-1/100\r\n\r\nab\r\n--b--",
    );
    const parts = splitRangeResponse(206, 'multipart/byteranges; boundary="b"', body, [[0, 2], [10, 12]]);
    expect(parts.map(text)).toEqual(["ab", "kl"]);
  });

  it("handles single-range and full responses", () => {
    expect(text(splitRangeResponse(206, "image/jp2", enc.encode("xyz"), [[5, 8]])[0])).toBe("xyz");
    expect(splitRangeResponse(200, "image/jp2", enc.encode("0123456789"), [[2, 4], [7, 9]]).map(text)).toEqual(["23", "78"]);
    expect(() => splitRangeResponse(206, "image/jp2", enc.encode("xyz"), [[5, 8], [9, 10]])).toThrow();
    expect(() => splitRangeResponse(206, "multipart/byteranges; boundary=b", enc.encode("--b--"), [[0, 1]])).toThrow();
  });
});

describe("fileSource", () => {
  it("reads ranges and the header from a Blob", async () => {
    const buf = readFileSync(new URL("./fixtures/pcrl.jp2", import.meta.url));
    const src = fileSource(new Blob([buf]));
    const [a, b] = await src.read([[0, 4], [10, 20]]);
    expect(Array.from(a)).toEqual(Array.from(buf.subarray(0, 4)));
    expect(b.length).toBe(10);
    const layout = await readLayout(src, 64); // too short at first: must grow
    expect(layout.progression).toBe("PCRL");
  });
});
