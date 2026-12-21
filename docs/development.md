# Development

## Layout

```
src/engine/      Python package `csm` (the engine; `csm` command)
  pipeline.py      stages chained: analyze_raw / correct_raw, exported images
  mains.py         stage 0: mains comb (the core)
  global_stage.py  stage 1: one light over the whole frame
  local_stage.py   stage 2: fixture by fixture
  profiles.py      row profiles shared by the stages, noise floor
  output.py        inputs, writers (TIFF + JPEG, DNG, map), process_raw / process_image
  camera.py        EXIF, camera profiles (cameras.json: flicker period per model)
  backend.py       CuPy (GPU) or NumPy
  cli.py           command line
  probe.py         csm-probe: flicker report for a new camera
src/gui/         Python package `csm_gui` (`csm-gui` command)
  app.py           main window, job queue, culling
  analysis.py      analysis + previews + export for the GUI
  screening.py     fast cull decision
  frequency.py     period scan, suggestions, batch (normalised) comparison
  detect.py        Detect-frequency dialog
  progress.py      progress from runtime stage hooks
  sidecar.py       per-photo result cache
  viewer.py        before / after view
src/web/         browser app (JavaScript port of the mains stage)
tools/           benchmark, calibration, measurement, simulation
tests/           end-to-end, regression, false positives, GUI offscreen
docs/            this documentation
```

```mermaid
flowchart LR
    cli["csm, csm-probe<br/>(CLI)"] --> engine["csm<br/>(src/engine)"]
    gui["csm_gui<br/>(src/gui)"] --> engine
    tools["tools/"] --> engine
    tests["tests/"] --> engine
    tests --> tools
    tests --> gui
    web["src/web<br/>(JS port of mains.py)"] -. "parity test" .-> engine
```

`pyproject.toml` maps `src/engine` to the `csm` package and `src/gui` to `csm_gui`. After
`pip install -e .` both can be imported from anywhere.

## Tests

| command | checks | baseline |
|---|---|---|
| `python tests/test_regression.py` | real ARWs: lines (and corrected data) vs reference | identical |
| `python tests/test_e2e.py && python tests/check_truth.py` | simulated DNGs through `csm` and `tools/measure.py` | pwm240 ~61%, pwm600 ~77%, local_red ~40%, local_weak missed, clean OK |
| `python tests/test_clean_raw.py` | false positives, RAW path | 2/17 (coins, blinds) |
| `python tools/calib_jpeg.py` | false positives + local fixtures, JPEG path | no clean scene accepted |
| `python tests/gui_screen_negatives.py` | GUI screening false positives | 0/18 |
| `QT_QPA_PLATFORM=offscreen python tests/gui_offscreen.py OUT test_photos_raw` | the GUI, scripted, with screenshots | runs |

Real photos (`test_photos_raw/`) and outputs (`out/`) are not in git.

## Tools

| tool | purpose |
|---|---|
| `tools/bench_mains.py` | ground truth: simulated venue flicker on real clean mosaics → % removed |
| `tools/calib_mains.py` | statistics behind the mains acceptance thresholds (negatives, positives, real) |
| `tools/measure.py` + `tools/labels.csv` | band power in labelled boxes, before / after, on real files |
| `tools/synthetic.py` | physics simulation (mosaic, noise, rolling shutter), test scenes, DNG writer |

## Rules

- Measure, don't eyeball. Report numbers per file: band power in the labelled box before and
  after, and the correction applied in an unlit control box.
- Don't loosen a threshold to win on one image without re-running the false-positive suites
  (`tools/calib_mains.py`, `tests/test_clean_raw.py`, `tools/calib_jpeg.py`), and report any false
  positives.
- Prefer the RAW path. Bands are around 0.1–0.2 stops, and JPEG exports are close to the noise floor.
- Never modify inputs. Outputs go to `out/`, or next to the input with a `_csm` suffix.
- With many workers keep `OMP_NUM_THREADS` small, and run at most 4 GPU (CuPy) processes at once.
