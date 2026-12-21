"""Full analysis of one RAW for the GUI: the csm pipeline + half-resolution previews (before, after,
correction map), and export of the result. Qt-free."""
from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, field, is_dataclass

import numpy as np

import csm
import csm.pipeline as pipeline

A6700_PERIOD = 645.0                       # sensor rows per 100 Hz cycle (A6700 full-res electronic shutter)
OUTPUT_SUBFOLDER = "csm"                   # default export folder, next to the photos
_FLIP_K = {0: 0, 3: 2, 5: 1, 6: -1}        # LibRaw flip -> np.rot90 k (counter-clockwise)


def list_raws(folder: str) -> list[str]:
    """RAW files directly in `folder` (no outputs, no hidden files)."""
    out = []
    for f in sorted(os.listdir(folder)):
        p = os.path.join(folder, f)
        if os.path.isfile(p) and csm.output.SUFFIX not in f and not f.startswith(".") and csm.is_raw(p):
            out.append(p)
    return out


def make_cfg(period: float, gpu: bool, use_global: bool, use_local: bool) -> dict:
    return {**csm.DEFAULTS, "mains_period": float(period), "gpu": "auto" if gpu else False,
            "global": bool(use_global), "local": bool(use_local)}


@dataclass
class Result:
    """One analysed file as the GUI shows it. `state` (the csm.RawState, ~300 MB) is kept only for
    the most recent files; a result loaded from a sidecar has previews but no state."""
    path: str
    banded: bool = False
    lines: list = field(default_factory=list)
    before: np.ndarray | None = None      # uint8 H x W x 3, half resolution, display orientation
    after: np.ndarray | None = None
    cmap: np.ndarray | None = None        # correction map
    seconds: float = 0.0
    error: str = ""
    meta: dict = field(default_factory=dict)
    state: object = None
    corrected: np.ndarray | None = None
    cached: dict | None = None            # {"dir": ..., "previews": {name: file}} when from a sidecar

    def summary(self) -> str:
        if self.error:
            return f"error: {self.error}"
        acc = [l for l in self.lines if l.accepted]
        if not acc:
            return "no flicker banding detected"
        return "; ".join(f"{l.kind} {l.period_rows:.1f} rows, {l.peak_amp_stops:.2f} st" for l in acc)

    def ensure_previews(self):
        """Load the preview images from the sidecar on first use."""
        if self.before is None and self.cached:
            from . import sidecar
            pv, d = self.cached.get("previews", {}), self.cached["dir"]
            self.before = sidecar.load_image(d, pv["before"]) if "before" in pv else None
            self.after = sidecar.load_image(d, pv["after"]) if "after" in pv else self.before
            self.cmap = sidecar.load_image(d, pv["map"]) if "map" in pv else None

    def to_record(self):
        return {"banded": self.banded, "seconds": self.seconds, "meta": self.meta,
                "lines": [asdict(l) if is_dataclass(l) else dict(vars(l)) for l in self.lines]}

    @classmethod
    def from_record(cls, path, rec, d):
        from . import sidecar
        return cls(path=path, banded=rec["banded"], lines=sidecar.lines_from(rec["lines"]), seconds=rec["seconds"],
                   meta=rec.get("meta", {}), cached={"dir": d, "previews": rec.get("previews", {})})


# ------------------------------------------------------------------ previews
def _render_linear(raw):
    """Half-size linear sRGB demosaic of a rawpy handle, 0..1."""
    import rawpy
    return raw.postprocess(half_size=True, use_camera_wb=True, no_auto_bright=True, output_bps=16,
                           gamma=(1, 1), output_color=rawpy.ColorSpace.sRGB).astype(np.float32) / 65535.0


def _to_srgb8(lin, scale):
    x = np.clip(lin * scale, 0, 1)
    x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.ascontiguousarray((x * 255 + 0.5).astype(np.uint8))


def _correction_map(gain_maps, before, flip):
    """Signed correction over a dim copy of the image: green = brightened, magenta = darkened,
    full colour at 0.75 stops (mean over the colour planes)."""
    gm = np.rot90(np.mean(np.stack(gain_maps), axis=0) / np.log(2), _FLIP_K.get(flip, 0))
    grey = 0.4 * before.mean(axis=2) / 255.0
    h, w = min(gm.shape[0], grey.shape[0]), min(gm.shape[1], grey.shape[1])
    pos = np.clip(gm[:h, :w] / 0.75, 0, 1)
    neg = np.clip(-gm[:h, :w] / 0.75, 0, 1)
    gr = grey[:h, :w]
    vis = np.stack([np.clip(gr + neg, 0, 1), np.clip(gr + pos, 0, 1), np.clip(gr + neg, 0, 1)], axis=2)
    return np.ascontiguousarray((vis * 255).astype(np.uint8))


def analyze(path: str, cfg: dict, progress=None, cancelled=lambda: False) -> Result:
    """Pipeline + previews for one RAW; nothing written. progress(fraction, text, elapsed, remaining)."""
    from .progress import Tracker
    t0 = time.time()
    try:
        with Tracker(progress or (lambda *a: None), cancelled) as tr:
            res = _analyze(path, cfg, tr)
    except Exception as ex:                   # keep the batch going
        res = Result(path=path, error=str(ex))
    res.seconds = time.time() - t0
    return res


def _analyze(path, cfg, tracker):
    import rawpy
    st = pipeline.analyze_raw(path, cfg)
    tracker.previews()
    res = Result(path=path, lines=st.lines, banded=st.banded, state=st,
                 meta=dict(width=int(st.raw.sizes.width), height=int(st.raw.sizes.height), flip=int(st.raw.sizes.flip)))
    # previews from fresh handles: a half-size postprocess changes a handle's internal state, and
    # st.raw must stay intact for export
    with rawpy.imread(path) as r0:
        lin_before = _render_linear(r0)
    scale = float(np.clip(0.85 / max(np.percentile(lin_before[..., 1], 99.5), 1e-4), 1.0, 64.0))
    res.before = _to_srgb8(lin_before, scale)
    if not st.banded:
        res.after = res.before
        return res
    res.corrected = pipeline.correct_raw(st)
    with rawpy.imread(path) as r1:
        r1.raw_image_visible[:] = np.round(res.corrected + st.blk).astype(r1.raw_image_visible.dtype)
        res.after = _to_srgb8(_render_linear(r1), scale)
    res.cmap = _correction_map(st.gain_maps, res.before, res.meta["flip"])
    return res


def export(res: Result, out_dir: str, fmt: str) -> list[str]:
    """Write the corrected files of an analysis that still holds its state (never overwrites)."""
    if res.state is None:
        raise ValueError("analysis state not in memory")
    return csm.export_raw(res.state, res.path, out_dir, fmt, corrected=res.corrected)


def thumbnail(path: str):
    """The camera's embedded preview: ("jpeg", bytes) or ("rgb", uint8 array). Raises on failure."""
    import rawpy
    with rawpy.imread(path) as raw:
        th = raw.extract_thumb()
    if th.format == rawpy.ThumbFormat.JPEG:
        return "jpeg", bytes(th.data)
    return "rgb", np.ascontiguousarray(th.data)
