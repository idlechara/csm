# Contributing

CSM was built on one camera, a Sony A6700, at 50 Hz mains. What helps most is data from other
cameras, other mains frequencies and other lights. Each new case either confirms the method or
shows where it breaks.

```mermaid
flowchart LR
    run["Run csm on<br/>your photos"] --> probe["csm-probe<br/>(numbers only)"]
    probe --> issue["Open an issue<br/>+ csm_probe.json"]
    issue --> profile["Camera profile PR<br/>(cameras.json)"]
    issue --> fix["Bad result:<br/>map + RAW if possible"]
    profile --> tests["Regression and<br/>false-positive checks"]
```

## 1. Run it on your photos

```bash
docker build -t csm .                                   # or: pip install -e ".[dng]"
docker run --rm -v "$PWD:/data" csm /data -n            # dry run: does it see banding?
docker run --rm -v "$PWD:/data" csm /data -o /data/out  # corrected TIFF + JPEG + correction map
```

Pick 3–10 banded frames from one camera and venue, ideally all shot at the same shutter speed.

## 2. Probe them

```bash
docker run --rm -v "$PWD:/data" --entrypoint csm-probe csm /data -o /data/csm_probe.json --anonymize
# 60 Hz country: add --mains 60
```

`csm_probe.json` contains numbers only: camera model, shutter, ISO, sensor size, the comb score
over 400–1000 rows and the detection statistics. There's no image data in it, and `--anonymize`
also leaves out file names and capture times. The probe prints a suggested camera profile too,
which is the flicker period in sensor rows.

## 3. Open an issue

For a new camera, mains frequency or kind of light, use the *Camera or configuration* form and
attach `csm_probe.json`. A link to one or two RAW files helps a lot. Say whether I can add them to
the test set.

If the result is bad (banding left over, damage, or a clean photo that got changed), use the *Bad
result* form. Attach the `_map.jpg`, and the RAW if you can share it.

## 4. Pull requests

A camera profile is one entry in [`src/engine/cameras.json`](src/engine/cameras.json), keyed by the
EXIF model, with the probe's numbers as evidence. Several frames whose single-frame best periods
agree within about 1% are good evidence. One frame isn't enough, because it only locates the period
to ±1.5%.

For code changes, run the checks in [docs/development.md](docs/development.md#tests) and post the
numbers before and after. `tests/test_regression.py` has to stay identical unless the change is
meant to alter results, and the false-positive suites must not get worse. If you change a
threshold, re-run the calibration (`tools/calib_mains.py`).

[docs/validation.md](docs/validation.md) describes how results are measured.
