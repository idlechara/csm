# CSM: Comb-Shrinkage-Mains algorithm for debanding raw images

CSM removes the horizontal bands that LED and mains-powered lights leave in photos taken with an
electronic shutter. It works on the RAW data, before demosaicing.

![before / after](docs/images/before-after-stage.png)

I shoot gigs on a Sony A6700 with the electronic shutter, and I wrote this to rescue the banded
photos. It's a personal experiment, tuned for that camera at 50 Hz mains. If you have banded RAWs
from other cameras, from 60 Hz countries or under other lights, I'd like to see them; see
[CONTRIBUTING.md](CONTRIBUTING.md). If you can shoot at 1/100 s or 1/50 s, or with the mechanical
shutter, you won't get the bands at all.

## How it works

Venue lights on 50 Hz mains flicker at 100 Hz. The sensor is read one row at a time, so on the
A6700 one flicker cycle spans 645 sensor rows. CSM fits a comb of 16 harmonics of that period,
with a separate waveform for each column strip, row window and colour. Each harmonic is shrunk
against the scene's own noise floor, so only what is clearly flicker gets removed. The details are
in [docs/method.md](docs/method.md).

```mermaid
flowchart LR
    raw["RAW mosaic"] --> mains["Mains comb<br/>16 harmonics of 645 rows"]
    mains --> rest["Global and per-fixture stages<br/>(other flicker, optional)"]
    rest --> fix["Divide out the gain"]
    fix --> out["TIFF + JPEG or DNG<br/>+ correction map"]
```

## Install

```bash
docker build -t csm .                                 # CPU; --target gpu for NVIDIA (CuPy)
# or
python3 -m venv .venv && .venv/bin/pip install -e ".[gui,dng]"   # add ,gpu for NVIDIA
```

## Use

```bash
csm photos/ -o fixed/            # corrected 16-bit TIFF + JPEG + correction map per banded RAW
csm-gui photos/                  # desktop app: cull a folder, compare before / after, export
docker run --rm -v "$PWD:/data" csm /data -o /data/fixed
```

![desktop app](docs/images/gui-main.png)

There's also a [browser version](docs/web.md). It runs locally and only has the mains stage.

## Results

On the A6700 test photos CSM removes 47–91% of the measured banding, in most cases down to the
noise floor. It flagged none of 17 flicker-free scenes. It doesn't handle bands that are cut by a
sharp, bright lamp. The numbers are in [docs/validation.md](docs/validation.md).

![lamp](docs/images/before-after-lamp.png)

## More

If you just want to use it, [usage](docs/usage.md) covers the command line and
[the desktop app page](docs/gui.md) covers culling a folder. There's also a
[browser version](docs/web.md). For how and why it works, read [the method](docs/method.md), and
[validation](docs/validation.md) has the numbers behind the results above.

To hack on it, start with [development](docs/development.md). If you have photos from another
camera, [CONTRIBUTING](CONTRIBUTING.md) explains what to send.
