# Browser app (`src/web`)

This runs the mains stage in the browser. You drop in an A6700 ARW and download a corrected DNG.
Everything runs locally with WebAssembly and Web Workers, and nothing is uploaded.

```bash
cd src/web
npm install
npm run dev          # http://localhost:5173 (sends the COOP/COEP headers LibRaw needs)
npm run build        # static site in dist/ (any static host, also under a sub-path)
```

On static hosts that can't set headers, a service worker (`public/coi-sw.js`) provides the
cross-origin isolation instead, and the page reloads once on the first visit. It needs a recent
Chrome, Edge or Firefox.

## What it does

1. It decodes the RAW with LibRaw compiled to WebAssembly (`libraw-wasm`). The Bayer mosaic is
   bit-identical to what `rawpy` gives.
2. It runs a float64 JavaScript port of the mains stage (`src/mains.js`, ported from
   `src/engine/mains.py`). The normal equations, about 90% of the work, run on a pool of workers.
3. It writes an uncompressed 16-bit DNG with the camera's colour matrix, white balance and levels
   (`src/dng.js`), plus a half-resolution preview JPEG and a correction map.

```mermaid
flowchart LR
    subgraph page["Page (main thread)"]
        ui["UI: drop ARW,<br/>settings, viewer"]
    end
    subgraph pw["Pipeline worker"]
        dec["LibRaw (WASM) decode"] --> ms["Mains stage<br/>(mains.js)"]
        ms --> corr["Correction, previews, DNG"]
    end
    subgraph pool["Worker pool"]
        g1["Normal equations"]
        g2["Normal equations"]
        g3["..."]
    end
    ui -- "ARW bytes" --> dec
    ms -- "strip batches" --> pool
    pool -- "M, b" --> ms
    corr -- "DNG, JPEG, map" --> ui
```

Only the mains stage is ported, since it does the work on venue frames. I didn't use WebGPU: it
only has float32, which isn't precise enough for the trend elimination, and the worker pool already
gets a frame done in about 10 s.

## Verified

| check | result |
|---|---|
| decode vs rawpy | identical mosaic |
| JS vs Python gains (`npm run parity`) | 2696: 6e-5 relative rms; 2280: 4e-4; 2567: 2e-4; decisions identical |
| browser DNG vs Python corrected mosaic | max 0.7 DN (rounding) |
| time, headless Chromium, 8 workers | ~10 s per frame (~27 s with the single-harmonic period refinement) |

## Tests

```bash
.venv/bin/python src/web/test/export_planes.py test_photos_raw/_DSC2696.ARW   # from the repo root
cd src/web && node test/parity.mjs _DSC2696                                  # JS vs Python gains
node test/e2e_browser.mjs ../../test_photos_raw/_DSC2696.ARW /tmp/out        # Playwright + Chromium
```

| file | role |
|---|---|
| `index.html`, `src/app.js`, `src/style.css` | UI |
| `src/pipeline.worker.js` | black subtraction, planes, mains stage, correction, previews, DNG |
| `src/mains.js` | the mains stage (+ noise floor, highlight shoulder, help test) |
| `src/normal.js` | normal equations with trend elimination (hot loop) |
| `src/numerics.js` | scipy-compatible filters, B-splines, small linear algebra |
| `src/pool.js`, `src/gram.worker.js` | worker pool |
| `src/render.js`, `src/dng.js` | preview / correction map, DNG writer |
| `public/coi-sw.js` | cross-origin isolation for static hosts |
