# Brain terrain explorer (web)

A Vite + React + three.js site that puts the brain terrain detections and the
`climate/` ice-table model on a 3D Mars globe.

- Pick an obliquity (15–45°) and a perihelion season, or press play to run the last 20 Myr
  (Laskar et al. 2004); the globe tilts to match.
- Blue: ice within 1 m that stays below 250 K. Orange to dark red: shallow ice that warms past 250 K,
  shaded by freeze–thaw cycles per Mars year.
- Dashed rings: the brain terrain bands in each hemisphere. Green and yellow dots: confirmed and
  candidate detections.
- The timeline strips colour each moment by the cycles per year in each band. The side chart shares one
  latitude axis for the detection rate per HiRISE image and the freeze–thaw cycles (per year, or the
  running total while the timeline is in use).

## Run

```bash
python scripts/export_web_data.py   # from the repo root: writes web/public/data/*.json and the basemap
python scripts/export_history.py    # obliquity timeline (downloads the Laskar solution once)
cd web
npm install
npm run dev        # http://localhost:5173
npm test           # vitest unit tests for src/data.ts
npm run build      # static site in web/dist (relative paths, host anywhere)
```

## Figures and video

With the site served (`npm run build && npx vite preview --port 4173`):

```bash
node scripts/capture.cjs globes ../figures/paper/globe        # globe panels for make_paper_figures.py
node scripts/capture.cjs movie /tmp/frames 50                  # whole 20 Myr, one frame per 50 kyr
ffmpeg -framerate 24 -i /tmp/frames/%05d.jpg -c:v libx264 -pix_fmt yuv420p -crf 20 explorer.mp4
```

The JSON in `public/data/` is generated; re-run the export script after re-running the model.
