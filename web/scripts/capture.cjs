/*
 * Capture still globe panels and an animation of the explorer for papers and talks.
 * Needs a built site served locally (npm run build && npx vite preview --port 4173) and Playwright.
 *
 *   node scripts/capture.cjs globes  ../figures/paper/globe     # PNG panels: 4 tilts x 2 perihelion seasons
 *   node scripts/capture.cjs movie   /tmp/frames 25             # JPEG frames, one every 25 kyr
 *   node scripts/capture.cjs movie   /tmp/frames 5 -7 -4         # every 5 kyr from 7 to 4 Myr ago
 *   ffmpeg -framerate 30 -i /tmp/frames/%05d.jpg -c:v libx264 -pix_fmt yuv420p -crf 20 explorer.mp4
 */
const { chromium } = require("playwright");
const fs = require("fs");
const path = require("path");

const URL = process.env.EXPLORER_URL || "http://localhost:4173/";
const ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"];

async function settle(page, ms = 150) {
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  await page.waitForTimeout(ms);
}

async function open(viewport) {
  const browser = await chromium.launch({ args: ARGS });
  const page = await browser.newPage({ viewport, deviceScaleFactor: 1 });
  await page.goto(URL);
  await page.waitForFunction(() => window.__explorer && document.querySelector("canvas"));
  await page.waitForTimeout(1500);
  await page.evaluate(() => window.__explorer.spin(false));
  return { browser, page };
}

async function globes(outDir) {
  fs.mkdirSync(outDir, { recursive: true });
  const { browser, page } = await open({ width: 900, height: 900 });
  await page.addStyleTag({ content: ".panel,.legend,.timeline,.sun{display:none!important}.app{grid-template-columns:1fr!important}" });
  await page.setViewportSize({ width: 900, height: 900 });
  await page.evaluate(() => window.__explorer.flatLight(true));
  for (const lp of [251, 71]) {
    for (const obl of [15, 25.19, 35, 45]) {
      await page.evaluate(([o, l]) => window.__explorer.climate(o, l), [obl, lp]);
      await settle(page, 400);
      const file = path.join(outDir, `globe_lp${lp}_obl${Math.round(obl)}.png`);
      await page.locator(".viewer").screenshot({ path: file });
      console.log(file);
    }
  }
  await browser.close();
}

async function movie(outDir, kyrPerFrame, fromMyr = -20, toMyr = 0) {
  fs.mkdirSync(outDir, { recursive: true });
  const { browser, page } = await open({ width: 1440, height: 810 });
  const meta = await page.evaluate(() =>
    fetch("data/history.json").then((r) => r.json()).then((h) => [h.frames.length, h.frame_kyr, h.frames[0].t]));
  const [n, frameKyr, t0] = meta;
  const step = kyrPerFrame / frameKyr;
  const first = Math.max(0, (fromMyr * 1000 - t0) / frameKyr);
  const last = Math.min(n - 1, (toMyr * 1000 - t0) / frameKyr);
  let k = 0;
  for (let p = first; p <= last; p += step, k++) {
    await page.evaluate((x) => window.__explorer.seek(x), p);
    await settle(page, 30);
    await page.screenshot({ path: path.join(outDir, `${String(k).padStart(5, "0")}.jpg`), type: "jpeg", quality: 88 });
    if (k % 100 === 0) console.log(`frame ${k}`);
  }
  await browser.close();
  console.log(`${k} frames in ${outDir}`);
}

const [mode, out, arg] = process.argv.slice(2);
(mode === "globes" ? globes(out) : mode === "movie" ? movie(out, Number(arg || 25), Number(process.argv[5] ?? -20), Number(process.argv[6] ?? 0)) : Promise.reject(new Error("mode: globes | movie")))
  .catch((e) => { console.error(e); process.exit(1); });
