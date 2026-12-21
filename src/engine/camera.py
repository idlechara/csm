"""Camera facts: EXIF (model, shutter, ISO, time) and the mains flicker period per camera model
(cameras.json). The period is a property of the sensor readout: 1 / (2 x mains Hz x row time)."""
from __future__ import annotations

import datetime
import json
import os

PROFILES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cameras.json")
DEFAULT_PERIOD_50HZ = 645.0          # Sony A6700 full resolution: the camera CSM was built on


def profiles() -> dict:
    with open(PROFILES_FILE) as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


def exif_info(path: str) -> dict:
    """Model, shutter (s and text), ISO, capture time and "night" (date shifted by 12 h, so a gig past
    midnight stays on its night) from a TIFF-based RAW (ARW, DNG, NEF, ...). Missing fields stay empty."""
    out = {"model": "", "exposure_s": None, "shutter": "?", "iso": None, "time": "", "night": ""}
    try:
        import tifffile
        with tifffile.TiffFile(path) as tf:
            tags = tf.pages[0].tags
            ex = tags.get("ExifTag").value if tags.get("ExifTag") else {}
            m = tags.get("Model")
            out["model"] = str(m.value).strip("\x00 ") if m else ""
        et = ex.get("ExposureTime")
        if et:
            s = et[0] / et[1] if isinstance(et, tuple) else float(et)
            out["exposure_s"] = s
            out["shutter"] = f"1/{round(1 / s)} s" if s < 0.5 else f"{s:.1f} s"
        iso = ex.get("ISOSpeedRatings") or ex.get("PhotographicSensitivity")
        out["iso"] = int(iso[0] if isinstance(iso, (tuple, list)) else iso) if iso else None
        t = ex.get("DateTimeOriginal") or ""
        out["time"] = t
        if t:
            dt = datetime.datetime.strptime(t, "%Y:%m:%d %H:%M:%S") - datetime.timedelta(hours=12)
            out["night"] = dt.strftime("%Y-%m-%d")
    except Exception:
        pass
    return out


def mains_period(model: str, mains_hz: float = 50.0):
    """(period in sensor rows, profile or None) for a camera model; the A6700 value when unknown."""
    prof = profiles().get(model)
    p50 = prof["period_50hz"] if prof else DEFAULT_PERIOD_50HZ
    return p50 * 50.0 / mains_hz, prof
