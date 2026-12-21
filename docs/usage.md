# Command line and Python

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e .                # engine + `csm` command
.venv/bin/pip install -e ".[gui,dng]"     # + desktop app, DNG output
.venv/bin/pip install -e ".[gpu]"         # + NVIDIA GPU (CuPy, CUDA 13 driver); without it: NumPy, slower
.venv/bin/pip install -r requirements.txt # everything, including the tools' dependencies
```

## `csm`

```bash
csm IMG.ARW                       # -> IMG_csm.tif (16-bit), IMG_csm.jpg, IMG_csm_map.jpg next to it
csm ~/gigs/2026-12-14 -o fixed/   # a whole folder
csm ~/gigs/2026-12-14 -n          # dry run: report only
csm IMG.ARW -f dng                # DNG with the corrected mosaic (experimental: no EXIF / lens data)
csm IMG.ARW --mains 60            # photos taken on 60 Hz mains
csm IMG.ARW --period 0            # search the period (628-665 rows) instead of using the camera's
csm export.jpg                    # exported JPEG / TIFF (weaker: no mains stage)
```

| option | meaning |
|---|---|
| `-o DIR` | output folder (default: next to each input) |
| `-n` | analyse and report only |
| `-f tiff\|dng` | RAW output format |
| `--mains 50\|60` | mains frequency where the photos were taken (default 50) |
| `--period P` | flicker period in sensor rows; overrides the camera profile (A6700: 645 at 50 Hz) |
| `--cpu` | don't use the GPU |
| `--readout-axis auto\|rows\|cols` | exports: bands horizontal (rows) or vertical (cols, portrait) |
| `--report FILE` | JSON report (default `csm_report.json`) |
| `--config FILE` | JSON overriding settings (`csm.DEFAULTS`, `csm.MAINS_DEFAULTS`), e.g. `{"global": false, "local": false}` |

For each RAW, `csm` reads the camera model from the EXIF and takes the period from
`src/engine/cameras.json`. A camera that isn't listed gets the A6700 period, and the output line
says so.

`BANDED` lines list the stage, period and strength that were removed. Clean frames aren't written,
and existing files are never overwritten (`-1`, `-2`, ... is added to the name). When in doubt,
look at the `_map.jpg`: green shows where the correction was applied, and how much.

For other cameras the period is `1 / (2 × mains frequency × row readout time)`. If you don't know
the readout time, measure the period with `csm-probe` (see [CONTRIBUTING.md](../CONTRIBUTING.md))
or with *Detect frequency* in the desktop app.

## Python

```python
import csm

st = csm.analyze_raw("IMG.ARW", {"global": False, "local": False})   # mains stage only
for line in st.lines:
    print(line.kind, line.period_rows, line.accepted, line.peak_amp_stops)
if st.banded:
    corrected = csm.correct_raw(st)            # black-subtracted float32 mosaic
    csm.export_raw(st, "IMG.ARW", "out/")      # TIFF + JPEG + map (fmt="dng" also works)
```

`csm.read_mosaic`, `csm.bayer_planes` and `csm.analyze_mosaic` work on mosaics in memory, and
`csm.mains.mains_pass` runs the mains stage on its own.
