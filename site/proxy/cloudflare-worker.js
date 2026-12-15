// Minimal HiRISE proxy for a deployed copy of the classifier page.
//
// hirise-pds.lpl.arizona.edu only sends CORS headers for pds-imaging.jpl.nasa.gov,
// so a page on another origin can't read it directly. This Cloudflare Worker
// forwards GET/HEAD requests (with their Range header) to that one host and adds
// CORS headers. Deploy it, then build the app with
//   VITE_HIRISE_PROXY=https://<your-worker>.workers.dev npm run build
//
// It only proxies /PDS/ paths on the HiRISE host, so it can't be used as an open proxy.

const UPSTREAM = "https://hirise-pds.lpl.arizona.edu";
const ALLOWED_ORIGINS = ["*"]; // narrow this to your site's origin

function cors(request) {
  const origin = request.headers.get("Origin") || "*";
  const allow = ALLOWED_ORIGINS.includes("*") || ALLOWED_ORIGINS.includes(origin) ? origin : "null";
  return {
    "Access-Control-Allow-Origin": allow,
    "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
    "Access-Control-Allow-Headers": "Range",
    "Access-Control-Expose-Headers": "Content-Range, Content-Length, Content-Type, Accept-Ranges",
    "Access-Control-Max-Age": "86400",
    "Cross-Origin-Resource-Policy": "cross-origin",
    Vary: "Origin",
  };
}

export default {
  async fetch(request) {
    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: cors(request) });
    if (request.method !== "GET" && request.method !== "HEAD") return new Response("method not allowed", { status: 405 });
    const url = new URL(request.url);
    if (!/^\/PDS\/[\w./-]+$/.test(url.pathname) || url.pathname.includes("..")) {
      return new Response("not found", { status: 404 });
    }
    const headers = new Headers();
    const range = request.headers.get("Range");
    if (range) headers.set("Range", range);
    const upstream = await fetch(UPSTREAM + url.pathname, { method: request.method, headers });
    const out = new Headers(upstream.headers);
    for (const [k, v] of Object.entries(cors(request))) out.set(k, v);
    return new Response(upstream.body, { status: upstream.status, headers: out });
  },
};
