/** HiRISE product names, PDS URLs and PDS label parsing. */

export const PDS_HOST = "hirise-pds.lpl.arizona.edu";
/** Same-origin path the dev server (or a deployed proxy) forwards to PDS_HOST. */
export const DEFAULT_PROXY = "/hirise-pds";

const ID = /^(PSP|ESP)_(\d{6})_(\d{4})$/;

/** Normalise "esp_016287_2205", "ESP_016287_2205_RED" or a HiRISE page URL to an observation id. */
export function parseObservationId(input: string): string | null {
  const m = /(PSP|ESP)_\d{6}_\d{4}/i.exec(input.trim());
  if (!m) return null;
  const id = m[0].toUpperCase();
  return ID.test(id) ? id : null;
}

/** Path of an observation's RED JPEG 2000 under /PDS/RDR. */
export function redJp2Path(id: string): string {
  const m = ID.exec(id);
  if (!m) throw new Error(`not a HiRISE observation id: ${id}`);
  const orbit = Number(m[2]);
  const lo = Math.floor(orbit / 100) * 100;
  const pad = (n: number) => String(n).padStart(6, "0");
  return `/PDS/RDR/${m[1]}/ORB_${pad(lo)}_${pad(lo + 99)}/${id}/${id}_RED.JP2`;
}

/**
 * Turn what the user typed into a URL to fetch. Observation ids and PDS URLs
 * go through the proxy; other http(s) URLs are used as they are and need CORS.
 */
export function resolveImageUrl(input: string, proxy = DEFAULT_PROXY): string | null {
  const text = input.trim();
  if (/^https?:\/\//i.test(text)) {
    let url: URL;
    try {
      url = new URL(text);
    } catch {
      return null;
    }
    if (url.hostname === PDS_HOST && /\.jp2$/i.test(url.pathname)) return `${proxy}${url.pathname}`;
    if (url.hostname === PDS_HOST || url.hostname.endsWith("uahirise.org")) {
      const id = parseObservationId(url.pathname);
      return id ? `${proxy}${redJp2Path(id)}` : null;
    }
    return /\.(jp2|j2k|j2c)$/i.test(url.pathname) ? url.toString() : null;
  }
  const id = parseObservationId(text);
  return id ? `${proxy}${redJp2Path(id)}` : null;
}

export interface LabelInfo {
  mapScale?: number;
  latitude?: number;
  longitude?: number;
  title?: string;
}

/** Pull the fields we use out of a PDS3 .LBL file. */
export function parseLabel(text: string): LabelInfo {
  const num = (key: string) => {
    const m = new RegExp(`^\\s*${key}\\s*=\\s*(-?[\\d.]+)`, "m").exec(text);
    return m ? Number(m[1]) : undefined;
  };
  const info: LabelInfo = {};
  const scale = /^\s*MAP_SCALE\s*=\s*([\d.]+)\s*<METERS\/PIXEL>/m.exec(text);
  if (scale) info.mapScale = Number(scale[1]);
  const lat = [num("MAXIMUM_LATITUDE"), num("MINIMUM_LATITUDE")];
  if (lat[0] !== undefined && lat[1] !== undefined) info.latitude = (lat[0] + lat[1]) / 2;
  const lon = [num("EASTERNMOST_LONGITUDE"), num("WESTERNMOST_LONGITUDE")];
  if (lon[0] !== undefined && lon[1] !== undefined) info.longitude = (lon[0] + lon[1]) / 2;
  const title = /RATIONALE_DESC\s*=\s*"([^"]*)"/.exec(text);
  if (title) info.title = title[1].replace(/\s+/g, " ").trim();
  return info;
}

/**
 * Wavelet levels to drop so the image is close to the classifier's training
 * scale (1 m/px: 0.25 m images at level 2, 0.5 m images at level 1).
 */
export function reduceForScale(mapScale: number, targetScale = 1): number {
  if (!(mapScale > 0)) throw new Error("map scale must be positive");
  return Math.max(0, Math.round(Math.log2(targetScale / mapScale)));
}

/** Direct links for an observation (downloads work in the browser; fetch() doesn't, because of CORS). */
export function pdsPaths(id: string): { jp2: string; lbl: string; thumb: string; browse: string; nomap: string; page: string } {
  const red = redJp2Path(id);
  const extras = red.replace("/PDS/RDR/", "/PDS/EXTRAS/RDR/").replace(/_RED\.JP2$/, "_RED");
  const host = `https://${PDS_HOST}`;
  return {
    jp2: `${host}${red}`,
    lbl: `${host}${red.replace(/\.JP2$/, ".LBL")}`,
    thumb: `${host}${extras}.thumb.jpg`,
    browse: `${host}${extras}.browse.jpg`,
    // Not map-projected: the full swath is 2048 px wide (about 3 m/px), so detail is finer than the browse image.
    nomap: `${host}${extras}.NOMAP.browse.jpg`,
    page: `https://www.uahirise.org/${id}`,
  };
}
