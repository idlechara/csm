"""Sidecar cache: screening, analysis summaries + previews, and frequency scans per RAW file, so a
folder re-opens instantly. Never touches the RAW: everything goes into a hidden `.csm/` folder
next to the photos ("folder" mode), or into ~/.cache/csm/sidecars/ ("cache" mode, also the
fallback when the photo folder is read-only). Entries are tied to the file's size + mtime and to the
settings that produced them (period, stages, scan range)."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import asdict, is_dataclass
from types import SimpleNamespace

import numpy as np

VERSION = 1
CACHE_ROOT = os.path.join(os.path.expanduser("~"), ".cache", "csm", "sidecars")
MODES = ("folder", "cache", "off")
SIDECAR_DIR = ".csm"


def _cache_dir(folder):
    return os.path.join(CACHE_ROOT, hashlib.sha1(os.path.abspath(folder).encode()).hexdigest()[:16])


def sidecar_dir(path, mode):
    folder = os.path.dirname(os.path.abspath(path))
    if mode == "folder":
        d = os.path.join(folder, SIDECAR_DIR)
        if os.path.isdir(d) and os.access(d, os.W_OK) or os.access(folder, os.W_OK):
            return d
    return _cache_dir(folder)


def _json_path(path, mode):
    return os.path.join(sidecar_dir(path, mode), os.path.basename(path) + ".json")


def _fingerprint(path):
    st = os.stat(path)
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def load(path, mode):
    """The sidecar dict for this RAW, {} when missing / stale / disabled. Looks in both places."""
    if mode == "off":
        return {}
    for m in (mode, "cache" if mode == "folder" else "folder"):
        try:
            with open(_json_path(path, m)) as f:
                d = json.load(f)
            if d.get("version") == VERSION and d.get("file") == _fingerprint(path):
                d["_dir"] = sidecar_dir(path, m)
                return d
        except (OSError, ValueError):
            continue
    return {}


def update(path, mode, section, key, value):
    """Read-modify-write one entry (atomic replace)."""
    if mode == "off":
        return
    d = load(path, mode)
    d.pop("_dir", None)
    if not d:
        d = {"version": VERSION, "file": _fingerprint(path), "name": os.path.basename(path)}
    d.setdefault(section, {})[key] = value
    d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    jp = _json_path(path, mode)
    os.makedirs(os.path.dirname(jp), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(jp), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(d, f, indent=1, default=_jsonable)
    os.replace(tmp, jp)


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if is_dataclass(o):
        return asdict(o)
    if isinstance(o, SimpleNamespace):
        return vars(o)
    raise TypeError(type(o))


# ---------------------------------------------------------------- keys
def screen_key(period):
    return f"{period:.2f}"


def analysis_key(cfg):
    return f"{cfg['mains_period']:.2f}|g{int(bool(cfg['global']))}|l{int(bool(cfg['local']))}"


def scan_key(pmin, pmax, step):
    return f"{pmin:.1f}-{pmax:.1f}/{step:.2f}"


def evidence_key(period):
    return f"{period:.2f}"


# ---------------------------------------------------------------- previews
def save_previews(path, mode, akey, images):
    """images: name -> RGB uint8 array. Returns name -> file name (relative to the sidecar dir)."""
    import cv2
    d = sidecar_dir(path, mode)
    os.makedirs(d, exist_ok=True)
    tag = hashlib.sha1(akey.encode()).hexdigest()[:8]
    out = {}
    for name, img in images.items():
        if img is None:
            continue
        fn = f"{os.path.basename(path)}.{tag}.{name}.jpg"
        cv2.imwrite(os.path.join(d, fn), np.ascontiguousarray(img[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 92])
        out[name] = fn
    return out


def load_image(d, fn):
    import cv2
    img = cv2.imread(os.path.join(d, fn), cv2.IMREAD_COLOR)
    return None if img is None else np.ascontiguousarray(img[:, :, ::-1])


def lines_from(records):
    return [SimpleNamespace(**r) for r in records]
