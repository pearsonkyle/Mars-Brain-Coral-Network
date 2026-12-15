import { NeedMoreData, parseHeader, type ByteRange, type CodestreamLayout } from "./codestream";

/** Something we can read byte ranges from: a dropped File or an HTTP URL. */
export interface RangeSource {
  name: string;
  /** Read ranges, calling ``onBytes`` with the count of bytes as they arrive. */
  read(ranges: ByteRange[], onBytes?: (n: number) => void): Promise<Uint8Array[]>;
  /** Read the whole resource (fallback for files without PLT markers). */
  readAll(onBytes?: (n: number) => void): Promise<Uint8Array>;
}

export function fileSource(file: Blob, name = "file"): RangeSource {
  return {
    name,
    async read(ranges, onBytes) {
      // Thousands of small slices: read several at once, or the disk round trips add up.
      const out: Uint8Array[] = new Array(ranges.length);
      let next = 0;
      const reader = async () => {
        while (next < ranges.length) {
          const i = next++;
          const [a, b] = ranges[i];
          out[i] = new Uint8Array(await file.slice(a, b).arrayBuffer());
          onBytes?.(b - a);
        }
      };
      await Promise.all(Array.from({ length: Math.min(16, ranges.length) }, reader));
      return out;
    },
    async readAll(onBytes) {
      const buf = new Uint8Array(await file.arrayBuffer());
      onBytes?.(buf.length);
      return buf;
    },
  };
}

export interface HttpOptions {
  /** Ranges per request (multipart/byteranges). Keep the Range header under ~8 KB. */
  rangesPerRequest?: number;
  concurrency?: number;
  signal?: AbortSignal;
}

async function readBody(resp: Response, onBytes?: (n: number) => void): Promise<Uint8Array> {
  if (!resp.body) return new Uint8Array(await resp.arrayBuffer());
  const reader = resp.body.getReader();
  const parts: Uint8Array[] = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    total += value.length;
    onBytes?.(value.length);
  }
  const out = new Uint8Array(total);
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

export class RangesNotSupported extends Error {}

export function httpSource(url: string, opts: HttpOptions = {}): RangeSource {
  const { concurrency = 4, signal } = opts;
  let perRequest = opts.rangesPerRequest ?? 200;

  async function request(group: ByteRange[], onBytes?: (n: number) => void): Promise<Uint8Array[]> {
    const spec = group.map(([a, b]) => `${a}-${b - 1}`).join(",");
    const resp = await fetch(url, { headers: { Range: `bytes=${spec}` }, signal });
    if (resp.status === 200) {
      // The server ignored the Range header; don't download the whole file.
      await resp.body?.cancel();
      throw new RangesNotSupported(`${url} ignored the Range header`);
    }
    if (resp.status !== 206) throw new Error(`HTTP ${resp.status} for ${url}`);
    const data = await readBody(resp, onBytes);
    return splitRangeResponse(resp.status, resp.headers.get("Content-Type") ?? "", data, group);
  }

  return {
    name: url,
    async read(ranges, onBytes) {
      const out: Uint8Array[] = new Array(ranges.length);
      let next = 0;
      const worker = async () => {
        while (next < ranges.length) {
          const start = next;
          const group = ranges.slice(start, start + perRequest);
          next += group.length;
          let parts: Uint8Array[];
          try {
            parts = await request(group, onBytes);
          } catch (e) {
            if (!(e instanceof RangesNotSupported) || group.length === 1) throw e;
            // Some servers and proxies only honour one range per request.
            perRequest = 1;
            parts = [];
            for (const r of group) parts.push(...(await request([r], onBytes)));
          }
          parts.forEach((p, i) => (out[start + i] = p));
        }
      };
      await Promise.all(Array.from({ length: concurrency }, worker));
      return out;
    },
    async readAll(onBytes) {
      const resp = await fetch(url, { signal });
      if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
      return readBody(resp, onBytes);
    },
  };
}

function indexOf(hay: Uint8Array, needle: Uint8Array, from: number): number {
  const first = needle[0];
  outer: for (let i = hay.indexOf(first, from); i >= 0 && i <= hay.length - needle.length; i = hay.indexOf(first, i + 1)) {
    for (let j = 1; j < needle.length; j++) if (hay[i + j] !== needle[j]) continue outer;
    return i;
  }
  return -1;
}

/** Split a range response into one array per requested range. */
export function splitRangeResponse(
  status: number,
  contentType: string,
  data: Uint8Array,
  ranges: ByteRange[],
): Uint8Array[] {
  if (status === 200) return ranges.map(([a, b]) => data.subarray(a, b));
  if (status !== 206) throw new Error(`unexpected HTTP status ${status}`);
  if (!contentType.includes("multipart/byteranges")) {
    if (ranges.length !== 1) throw new Error("server answered a multi-range request with one range");
    return [data];
  }
  const boundary = contentType.split("boundary=")[1].trim().replace(/^"|"$/g, "");
  const enc = new TextEncoder();
  const delim = enc.encode(`--${boundary}`);
  const crlf2 = enc.encode("\r\n\r\n");
  const dec = new TextDecoder("latin1");
  const parts = new Map<number, Uint8Array>();
  let pos = 0;
  for (;;) {
    pos = indexOf(data, delim, pos);
    if (pos < 0 || (data[pos + delim.length] === 0x2d && data[pos + delim.length + 1] === 0x2d)) break;
    const headEnd = indexOf(data, crlf2, pos);
    const head = dec.decode(data.subarray(pos, headEnd));
    const m = /content-range:\s*bytes\s+(\d+)-(\d+)/i.exec(head);
    if (!m) throw new Error("multipart part without Content-Range");
    const start = Number(m[1]);
    const len = Number(m[2]) - start + 1;
    const bodyStart = headEnd + 4;
    parts.set(start, data.subarray(bodyStart, bodyStart + len));
    pos = bodyStart + len;
  }
  return ranges.map(([a, b]) => {
    const p = parts.get(a);
    if (!p) throw new Error(`range ${a}-${b} missing from multipart response`);
    return p.subarray(0, b - a);
  });
}

/** Read the header of ``source``, fetching more if the first guess is too short. */
export async function readLayout(source: RangeSource, firstBytes = 262144): Promise<CodestreamLayout> {
  let size = firstBytes;
  for (;;) {
    const [buf] = await source.read([[0, size]]);
    try {
      return parseHeader(buf);
    } catch (e) {
      if (!(e instanceof NeedMoreData) || buf.length < size) throw e;
      size = Math.max(e.needed, size * 2);
    }
  }
}
