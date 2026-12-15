# Brain terrain explorer (web)

A Vite + React + three.js site that puts the brain terrain detections and the
`climate/` ice-table model on a 3D Mars globe.

- Pick an obliquity (15–45°) and a perihelion season; the globe tilts to match.
- Blue: equilibrium ice table within 1 m. Orange: where ice 2 cm deep would pass 250 K.
- Green rings: the 34.4–43.8°N band where brain terrain clusters.
- White and grey dots: confirmed and candidate detections.
- The side chart shares one latitude axis for the detection rate per HiRISE image and the ice-table depth.

## Run

```bash
python scripts/export_web_data.py   # from the repo root: writes web/public/data/*.json and the basemap
cd web
npm install
npm run dev        # http://localhost:5173
npm test           # vitest unit tests for src/data.ts
npm run build      # static site in web/dist (relative paths, host anywhere)
```

The JSON in `public/data/` is generated; re-run the export script after re-running the model.
