"""The three stages chained, for camera RAWs (Bayer mosaic, best) and exported JPEG / TIFF images.

    0. mains   (mains.py, RAW only)  every venue light on the 50 Hz mains: 100 Hz, ~645 sensor rows
    1. global  (global_stage.py)     one light over the whole frame, any period
    2. local   (local_stage.py)      each remaining fixture separately

Each stage works on the planes left by the previous one; periods removed by the mains comb are
skipped later. The gains are summed and divided out in one step (correct_raw / correct_image).
Highlights: see shoulder_gain.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .global_stage import GlobalResult, global_pass
from .local_stage import LOCAL_DEFAULTS, local_pass
from .mains import mains_pass
from .profiles import noise_floor_raw

DEFAULTS = dict(LOCAL_DEFAULTS, mains=True, **{"global": True, "local": True}, gpu="auto")


@dataclass
class Line:
    """One periodic band found by a stage."""
    period_rows: float              # period in readout (sensor) rows
    snr: float                      # stage-specific detection score
    coherence: float                # stage-specific agreement score (mains: help ratio)
    accepted: bool
    z: float = 0.0
    cycles: float = 0.0             # flicker cycles across the frame / significant extent
    peak_amp_stops: float = 0.0     # strongest banding removed, peak to peak
    coverage_pct: float = 0.0       # % of the frame corrected
    kind: str = "local"             # "mains", "global", "global-scaled" or "local"


@dataclass
class Report:
    """Per-file summary written by the CLI."""
    file: str
    banded: bool
    lines: list = field(default_factory=list)
    output: str | None = None
    note: str = ""


# ------------------------------------------------------------------ RAW
@dataclass
class RawState:
    """Everything needed to correct or measure one RAW after analysis."""
    raw: object                      # rawpy handle (kept open for writing)
    cfa: np.ndarray                  # black-subtracted mosaic, float32
    blk: np.ndarray                  # per-pixel black level
    white: float                     # white level above black
    planes: list                     # 4 Bayer planes (raster order)
    idx: list                        # (row, column) offset of each plane in the mosaic
    lines: list                      # Line objects, mains first
    gain_maps: list | None           # natural-log gain per plane (rows x cols), None when clean

    @property
    def banded(self):
        return any(l.accepted for l in self.lines)


def read_mosaic(path, keep_open=False):
    """Black-subtracted float32 mosaic of a 2x2 Bayer RAW: (cfa, per-pixel black, white above black,
    rawpy handle or None)."""
    import rawpy
    raw = rawpy.imread(path)
    if raw.raw_pattern is None or raw.raw_pattern.shape != (2, 2):
        raw.close()
        raise ValueError("only 2x2 Bayer sensors are supported")
    black = np.array(raw.black_level_per_channel, dtype=np.float32)
    blk = black[raw.raw_colors_visible]
    white = float(raw.white_level) - float(black.max())
    cfa = np.maximum(raw.raw_image_visible.astype(np.float32) - blk, 0)
    if not keep_open:
        raw.close()
        raw = None
    return cfa, blk, white, raw


def analyze_raw(path, cfg=None):
    """Read a 2x2 Bayer RAW and run the stages. Nothing is written."""
    cfg = {**DEFAULTS, **(cfg or {})}
    cfa, blk, white, raw = read_mosaic(path, keep_open=True)
    planes, idx, lines, gains = analyze_mosaic(cfa, white, cfg)
    return RawState(raw, cfa, blk, white, planes, idx, lines, gains)


def bayer_planes(cfa, white):
    """The four Bayer planes of a black-subtracted mosaic, their usable-pixel masks, the sensor row
    of each plane row, and each plane's offset in the mosaic."""
    planes, valids, rows, idx = [], [], [], []
    for i in (0, 1):
        for j in (0, 1):
            p = np.ascontiguousarray(cfa[i::2, j::2])
            planes.append(p)
            valids.append((p > 12) & (p < 0.97 * white))
            rows.append(2 * np.arange(p.shape[0], dtype=np.float64) + i)
            idx.append((i, j))
    return planes, valids, rows, idx


def analyze_mosaic(cfa, white, cfg):
    """The stages on a black-subtracted 2x2 Bayer mosaic. Returns (planes, idx, lines, gains)."""
    cfg = {**DEFAULTS, **cfg}
    planes, valids, rows, idx = bayer_planes(cfa, white)
    nf = noise_floor_raw(cfa)
    m_lines, m_gains, comb = mains_stage(planes, valids, rows, {**cfg, "_white": white, "_noise_floor": nf})
    planes_m = planes if m_gains is None else [p * np.exp(-g) for p, g in zip(planes, m_gains)]
    if cfg["global"]:
        gl = global_pass(planes_m, valids, white=white, noise_floor=nf, min_period=8, row_scale=2,
                         cfg=cfg, exclude=comb)
    else:
        gl = GlobalResult([], None)
    planes_g = [p * np.exp(-gl.gain(c, p.shape[1])) for c, p in enumerate(planes_m)]
    if cfg["local"]:
        lines, corr = local_pass(planes_g, valids, rows, cfg, exclude_periods=comb, exclude_tol=0.015,
                                 extra_periods=_unhandled(gl))
    else:
        lines, corr = [], (lambda c: None)
    lines = m_lines + gl.lines + lines
    gains = None
    if any(l.accepted for l in lines):
        gains = []
        for c, p in enumerate(planes):
            g = np.broadcast_to(gl.gain(c, p.shape[1]), p.shape).astype(np.float32)
            if m_gains is not None:
                g = g + m_gains[c]
            loc = corr(c)
            gains.append(g + loc if loc is not None else g.copy())
    return planes, idx, lines, gains


def _unhandled(gl):
    """Global-stage candidates that were not removed there: proposals for the local stage."""
    return [c for c in gl.candidates
            if not any(abs(c[0] - l.period_rows) / l.period_rows < 0.03 for l in gl.lines if l.accepted)]


def mains_stage(planes, valids, rows, cfg):
    """Stage 0. Returns ([Line], gain maps or None, significant comb periods in sensor rows)."""
    if not cfg.get("mains", True):
        return [], None, []
    info, gains = mains_pass(planes, valids, rows, cfg)
    if not info.get("period"):
        return [], None, []
    line = Line(period_rows=info["period"], snr=info["ratio"], coherence=info["help"],
                accepted=bool(info["accepted"]), z=info["ratio"], cycles=round(rows[0][-1] / info["period"], 1),
                kind="mains")
    if gains is None:
        return [line], None, []
    lim = cfg.get("mains_max_gain_stops", 2.5) * np.log(2) / 2
    gains = [np.clip(g, -lim, lim) for g in gains]
    line.peak_amp_stops = round(float(max(np.ptp(g) for g in gains) / np.log(2)), 3)
    line.coverage_pct = info.get("coverage_pct", 100.0)
    comb = [info["period"] / (h + 1) for h, r in enumerate(info.get("per_harmonic_ratio", [])) if r >= 1.5]
    return [line], gains, comb


def shoulder_gain(p, g, white, knee=0.6, win=401):
    """Log gain actually divided out. Below knee x white: g. Towards clipping the reference moves
    from the band's mean to its brightest phase: g - w gmax, gmax = running max of g over ~one
    flicker period. A blown highlight's true value is unknown (>= white): darkening only its
    unclipped neighbours would draw an edge around it. Shifting the reference keeps bright rows as
    they are and lifts dark rows to them; clipped pixels are only ever brightened (they stay clipped)."""
    from scipy.ndimage import maximum_filter1d
    w = np.clip((p - knee * white) / ((0.97 - knee) * white), 0, 1)
    gmax = np.maximum(maximum_filter1d(g, size=min(win, g.shape[0]), axis=0, mode="nearest"), 0)
    return g - w * gmax


def correct_raw(st):
    """Corrected black-subtracted mosaic (float32)."""
    out = st.cfa.copy()
    if st.gain_maps is None:
        return out
    for (i, j), p, g in zip(st.idx, st.planes, st.gain_maps):
        out[i::2, j::2] = np.minimum(p * np.exp(-shoulder_gain(p, g, st.white)), st.white)
    return out


# ------------------------------------------------------------------ exported images (JPEG / TIFF)
def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


@dataclass
class ImageState:
    """An exported image after analysis, in readout orientation (bands along rows)."""
    img: np.ndarray                  # sRGB 0..1
    lin: np.ndarray                  # linear RGB
    bits: int
    axis: str                        # "rows" or "cols": file orientation vs readout
    planes: list                     # linear R, G, B
    lines: list
    gain_maps: list | None

    @property
    def banded(self):
        return any(l.accepted for l in self.lines)


def analyze_image(path, cfg, axis):
    """Global + local stages on an exported image (no mains stage: too little precision)."""
    import cv2
    cfg = {**DEFAULTS, **cfg}
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError("cannot read image")
    if raw.ndim == 2:
        raw = np.stack([raw] * 3, axis=2)
    bits = 16 if raw.dtype == np.uint16 else 8
    img = raw[:, :, :3][:, :, ::-1].astype(np.float32) / (65535 if bits == 16 else 255)
    if axis == "cols":
        img = np.ascontiguousarray(img.transpose(1, 0, 2))
    lin = srgb_to_linear(img).astype(np.float32)
    H = lin.shape[0]
    planes = [np.ascontiguousarray(lin[:, :, c]) for c in range(3)]
    q = 1 / (65535 if bits == 16 else 255)
    valids = [(img[:, :, c] > 4 * q) & (img[:, :, c] < 1 - 2 * q) for c in range(3)]
    rows = [np.arange(H, dtype=np.float64)] * 3
    gl = global_pass(planes, valids, white=1.0, noise_floor=0.002, min_period=12 if bits == 8 else 8,
                     row_scale=1, cfg=cfg)
    planes_g = [p * np.exp(-gl.gain(c, p.shape[1])) for c, p in enumerate(planes)]
    excl = (8.0, 16.0, 4.0, 8 / 3) if bits == 8 else ()              # JPEG block-grid lines
    if bits == 8:                                                     # 8-bit artefacts below ~9 rows
        cfg = {**cfg, "min_period": max(cfg["min_period"], 9.0)}
    lines, corr = local_pass(planes_g, valids, rows, cfg, exclude_periods=excl, extra_periods=_unhandled(gl))
    lines = gl.lines + lines
    gains = None
    if any(l.accepted for l in lines):
        gains = []
        for c in range(3):
            g = np.broadcast_to(gl.gain(c, lin.shape[1]), lin.shape[:2]).astype(np.float32)
            loc = corr(c)
            g = g + loc if loc is not None else g.copy()
            gains.append(shoulder_gain(lin[:, :, c], g, 1.0))
    return ImageState(img, lin, bits, axis, planes, lines, gains)


def correct_image(st):
    """Corrected linear RGB in readout orientation."""
    if st.gain_maps is None:
        return st.lin.copy()
    return st.lin * np.exp(-np.stack(st.gain_maps, axis=2))
