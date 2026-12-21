"""Physics simulation of rolling-shutter flicker, used by the benchmark, calibration and tests.

A scene (a real gig photo when available, linearised) becomes a 14-bit RGGB mosaic with shot and
read noise. Banding is simulated physically: each sensor row integrates a PWM / mains light
waveform over its own exposure window (row_gain), per colour if the light is RGB.
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BLACK, WHITE14 = 512, 16383
rng = np.random.default_rng(0)


FALLBACK_SHAPE = (2576, 1716)   # portrait export size of samples/DSC1214.jpg


def fallback_scene():
    """Gig-like stand-in when samples/ is absent: dim, high-contrast, saturated."""
    from skimage import data, transform
    im = transform.resize(data.astronaut().astype(np.float32) / 255, FALLBACK_SHAPE + (3,), order=1)
    yy, xx = np.mgrid[:FALLBACK_SHAPE[0], :FALLBACK_SHAPE[1]] / FALLBACK_SHAPE[0]
    spot = np.exp(-((yy - 0.35) ** 2 + (xx - 0.3) ** 2) / 0.08)          # one lit area, dark falloff
    im = im * (0.25 + 0.75 * spot[:, :, None]) * np.array([1.0, 0.55, 0.8])
    return np.clip(im, 0, 1).astype(np.float32)


def scene_from_jpeg(path):
    """Linear RGB scene in landscape sensor orientation from a (portrait) JPEG export; a built-in
    stand-in when the file is missing. Relative paths are relative to the repository root."""
    path = path if os.path.isabs(path) else os.path.join(ROOT, path)
    if os.path.exists(path):
        im = cv2.imread(path)[:, :, ::-1].astype(np.float32) / 255
    else:
        print(f"[synthetic] {path} missing: using built-in fallback scene", file=sys.stderr)
        im = fallback_scene()
    lin = np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4)
    lin = lin.transpose(1, 0, 2)               # back to landscape sensor orientation
    h, w = (lin.shape[0] // 2) * 2, (lin.shape[1] // 2) * 2
    return lin[:h, :w]


def mosaic(rgb, wb=(0.5, 1.0, 0.7)):
    """RGGB mosaic of a linear RGB image with a camera-like white balance."""
    h, w, _ = rgb.shape
    m = np.empty((h, w), np.float32)
    m[0::2, 0::2] = rgb[0::2, 0::2, 0] * wb[0]
    m[0::2, 1::2] = rgb[0::2, 1::2, 1] * wb[1]
    m[1::2, 0::2] = rgb[1::2, 0::2, 1] * wb[1]
    m[1::2, 1::2] = rgb[1::2, 1::2, 2] * wb[2]
    return m


def light(t, f, kind, duty, depth):
    """Light output at times t: PWM (duty cycle) or a mains-driven lamp (|sin|); mean ~1."""
    ph = (t * f) % 1.0
    if kind == "pwm":
        on = (ph < duty).astype(np.float64)
        return (1 - depth) + depth * on / duty      # mean ~1
    # mains-driven lamp: |sin| shape, 2x mains frequency already in f
    return (1 - depth) + depth * np.abs(np.sin(np.pi * ph)) * (np.pi / 2)


def row_gain(n_rows, readout_s, exposure_s, f, kind, duty, depth, phase=0.0):
    """Gain of each sensor row: the light averaged over that row's exposure window."""
    starts = phase + np.arange(n_rows) * readout_s / n_rows
    sub = 64
    tt = starts[:, None] + np.linspace(0, exposure_s, sub)[None, :]
    g = light(tt, f, kind, duty, depth).mean(axis=1)
    return g / g.mean()


def make_raw(scene, gains_rgb, photons_at_white=3000.0, read_noise=3.0, scale=0.55):
    """gains_rgb: (H,3) per-row gain per colour (RGB LEDs can differ)."""
    h, w, _ = scene.shape
    lit = scene * gains_rgb[:, None, :] if gains_rgb is not None else scene
    m = mosaic(lit) * scale                          # 0..~1 of white
    e = rng.poisson(np.clip(m, 0, None) * photons_at_white).astype(np.float32) / photons_at_white
    dn = e * (WHITE14 - BLACK) + rng.normal(0, read_noise, m.shape)
    dn = np.clip(np.round(dn), -BLACK, WHITE14 - BLACK)
    return dn.astype(np.float32)                     # black-subtracted


def plane_truth(gains_rgb):
    """Per-plane log gain from per-row RGB gains (RGGB)."""
    g = np.log(gains_rgb)
    return [g[0::2, 0], g[0::2, 1], g[1::2, 1], g[1::2, 2]]


def residual_stops(corrected, clean):
    """p2p of the remaining row-wise banding: log of row sums corr/clean over common valid pixels."""
    out = []
    planes = lambda m: [m[i::2, j::2] for i in (0, 1) for j in (0, 1)]          # noqa: E731
    for pc, pk in zip(planes(corrected), planes(clean)):
        ok = (pk > 30) & (pk < 0.95 * (WHITE14 - BLACK))
        prof = np.log(np.maximum((pc * ok).sum(1), 1) / np.maximum((pk * ok).sum(1), 1))
        prof = prof[ok.sum(1) > 50]
        # remove slow trend so only banding is measured
        x = np.arange(prof.size)
        prof = prof - np.polyval(np.polyfit(x, prof, 3), x)
        lo, hi = np.percentile(prof, [2, 98])
        out.append((hi - lo) / np.log(2))
    return max(out)


def save_dng(cfa_bs, path):
    """Write a black-subtracted simulated mosaic as a 14-bit RGGB DNG (sRGB-like colour matrix)."""
    from pidng.core import RAW2DNG, DNGTags, Tag
    from pidng.defs import CalibrationIlluminant, DNGVersion, Orientation, PhotometricInterpretation
    data = np.clip(np.round(cfa_bs + BLACK), 0, WHITE14).astype(np.uint16)
    h, w = data.shape
    t = DNGTags()
    for tag, v in [(Tag.ImageWidth, w), (Tag.ImageLength, h), (Tag.TileWidth, w), (Tag.TileLength, h),
                   (Tag.Orientation, Orientation.Horizontal),
                   (Tag.PhotometricInterpretation, PhotometricInterpretation.Color_Filter_Array),
                   (Tag.SamplesPerPixel, 1), (Tag.BitsPerSample, 16), (Tag.CFARepeatPatternDim, [2, 2]),
                   (Tag.CFAPattern, [0, 1, 1, 2]), (Tag.BlackLevel, BLACK), (Tag.WhiteLevel, WHITE14),
                   (Tag.ColorMatrix1, [[32404, 10000], [-15371, 10000], [-4985, 10000],
                                       [-9692, 10000], [18760, 10000], [415, 10000],
                                       [556, 10000], [-2040, 10000], [10572, 10000]]),
                   (Tag.CalibrationIlluminant1, CalibrationIlluminant.D65),
                   (Tag.AsShotNeutral, [[5000, 10000], [10000, 10000], [7000, 10000]]),
                   (Tag.BaselineExposure, [[0, 100]]), (Tag.Make, "Test"), (Tag.Model, "Synthetic"),
                   (Tag.DNGVersion, DNGVersion.V1_4), (Tag.DNGBackwardVersion, DNGVersion.V1_2),
                   (Tag.PreviewColorSpace, 2)]:
        t.set(tag, v)
    c = RAW2DNG()
    c.options(t, path="", compress=False)
    c.convert(data, filename=os.path.splitext(path)[0])


def clean_scenes(H, W):
    """Flicker-free linear test scenes (name, H x W x 3): 14 scikit-image scenes, the gig-like
    stand-in (and flipped), and a blinds texture (row-periodic scene) in its left quarter."""
    from skimage import data, transform
    from csm.pipeline import srgb_to_linear
    sk = [("astronaut", data.astronaut()), ("coffee", data.coffee()), ("rocket", data.rocket()),
          ("chelsea", data.chelsea()), ("camera", np.stack([data.camera()] * 3, -1)),
          ("coins", np.stack([data.coins()] * 3, -1)), ("motorcycle", data.stereo_motorcycle()[0]),
          ("hubble", data.hubble_deep_field()), ("ihc", data.immunohistochemistry()), ("retina", data.retina()),
          ("cat", data.cat()), ("brick", np.stack([data.brick()] * 3, -1)),
          ("grass", np.stack([data.grass()] * 3, -1)), ("gravel", np.stack([data.gravel()] * 3, -1))]
    for name, im in sk:
        x = transform.resize(im.astype(np.float32) / 255, (H, W), order=1)
        yield name, srgb_to_linear(x) * 0.35
    gig = srgb_to_linear(fallback_scene()).transpose(1, 0, 2)[:H, :W]
    yield "gig", gig
    yield "gig flipped", gig[::-1, ::-1].copy()
    blinds = gig.copy()
    yy = np.arange(H)[:, None]
    blinds[:, : W // 4] *= (1 + 0.6 * (np.sin(2 * np.pi * yy / 60) > 0))[:, :, None]
    yield "gig + blinds (left)", blinds
