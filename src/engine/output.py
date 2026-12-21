"""Files in and out: which inputs are RAW, and the corrected outputs.

Nothing is ever written over an input: outputs get a `_csm` suffix, and `unique_path` adds -1, -2,
... rather than overwrite an existing file.
"""
from __future__ import annotations

import os
from dataclasses import asdict

import numpy as np

from .pipeline import (Report, analyze_image, analyze_raw, correct_image, correct_raw, linear_to_srgb)

RAW_EXT = {".arw", ".dng", ".nef", ".cr2", ".cr3", ".raf", ".rw2", ".orf"}
IMG_EXT = {".jpg", ".jpeg", ".tif", ".tiff", ".png"}
SUFFIX = "_csm"


# ------------------------------------------------------------------ inputs
def is_raw(path):
    """By extension; files without a known image extension are sniffed with rawpy."""
    e = os.path.splitext(path)[1].lower()
    if e in RAW_EXT:
        return True
    if e in IMG_EXT:
        return False
    try:
        import rawpy
        with rawpy.imread(path) as r:
            return r.raw_pattern is not None
    except Exception:
        return False


def collect(paths):
    """Files to process: the given files, and images / RAWs found in the given folders (our own
    outputs, hidden files and side files are skipped)."""
    for p in paths:
        if not os.path.isdir(p):
            yield p
            continue
        for root, dirs, files in os.walk(p):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for f in sorted(files):
                full = os.path.join(root, f)
                if SUFFIX in f or f.startswith("."):
                    continue
                e = os.path.splitext(f)[1].lower()
                if e in RAW_EXT or e in IMG_EXT:
                    yield full
                elif e not in {".json", ".csv", ".txt", ".xmp", ".py", ".md"} and is_raw(full):
                    yield full                     # e.g. downloads saved without an extension


def unique_path(p):
    """p, or p with -1, -2, ... appended so an existing file is never overwritten."""
    if not os.path.exists(p):
        return p
    stem, ext = os.path.splitext(p)
    k = 1
    while os.path.exists(f"{stem}-{k}{ext}"):
        k += 1
    return f"{stem}-{k}{ext}"


# ------------------------------------------------------------------ RAW outputs
def write_tiff_jpeg(raw_path, corrected, blk, tif_path, jpg_path):
    """Demosaiced 16-bit sRGB TIFF of the corrected mosaic, plus an 8-bit JPEG for quick viewing."""
    import cv2
    import rawpy
    import tifffile
    with rawpy.imread(raw_path) as r:
        r.raw_image_visible[:] = np.round(corrected + blk).astype(r.raw_image_visible.dtype)
        rgb = r.postprocess(use_camera_wb=True, no_auto_bright=True, output_bps=16,
                            output_color=rawpy.ColorSpace.sRGB)
    tifffile.imwrite(tif_path, rgb, photometric="rgb", compression="zlib")
    cv2.imwrite(jpg_path, ((rgb.astype(np.float32) / 257) + 0.5).astype(np.uint8)[:, :, ::-1],
                [cv2.IMWRITE_JPEG_QUALITY, 92])


def write_dng(raw, corrected, blk, path_out):
    """Experimental: uncompressed DNG carrying the corrected mosaic (colour matrix, white balance and
    levels copied; no EXIF / lens data)."""
    from pidng.core import RAW2DNG, DNGTags, Tag
    from pidng.defs import CalibrationIlluminant, DNGVersion, Orientation, PhotometricInterpretation
    data = np.round(corrected + blk).astype(np.uint16)
    h, w = data.shape
    code = {"R": 0, "G": 1, "B": 2}
    desc = raw.color_desc.decode()
    pattern = [code[desc[c]] for c in raw.raw_pattern.ravel()]
    cm = [[int(round(v * 10000)), 10000] for v in raw.rgb_xyz_matrix[:3, :3].ravel()]
    wb = np.array(raw.camera_whitebalance[:3], dtype=np.float64)
    neutral = [[int(round(10000 / v)), 10000] for v in wb / wb[1]]
    t = DNGTags()
    t.set(Tag.ImageWidth, w)
    t.set(Tag.ImageLength, h)
    t.set(Tag.TileWidth, w)
    t.set(Tag.TileLength, h)
    t.set(Tag.Orientation, Orientation.Horizontal)
    t.set(Tag.PhotometricInterpretation, PhotometricInterpretation.Color_Filter_Array)
    t.set(Tag.SamplesPerPixel, 1)
    t.set(Tag.BitsPerSample, 16)
    t.set(Tag.CFARepeatPatternDim, [2, 2])
    t.set(Tag.CFAPattern, pattern)
    t.set(Tag.BlackLevel, int(round(float(blk.min()))))
    t.set(Tag.WhiteLevel, int(raw.white_level))
    t.set(Tag.ColorMatrix1, cm)
    t.set(Tag.CalibrationIlluminant1, CalibrationIlluminant.D65)
    t.set(Tag.AsShotNeutral, neutral)
    t.set(Tag.BaselineExposure, [[0, 100]])
    t.set(Tag.Make, "Sony")
    t.set(Tag.Model, "csm")
    t.set(Tag.DNGVersion, DNGVersion.V1_4)
    t.set(Tag.DNGBackwardVersion, DNGVersion.V1_2)
    t.set(Tag.PreviewColorSpace, 2)
    conv = RAW2DNG()
    conv.options(t, path="", compress=False)
    conv.convert(data, filename=os.path.splitext(path_out)[0])


def write_raw_map(st, path_out):
    """Half-resolution diagnostic JPEG: dim green plane + applied |correction| in green (full = 0.25 stops)."""
    import cv2
    g = 0.5 * (st.planes[1] + st.planes[2]) / st.white
    grey = 0.35 * np.sqrt(np.clip(g / max(np.percentile(g, 99), 1e-6), 0, 1))
    heat = np.clip(np.max(np.abs(np.stack(st.gain_maps)), axis=0) / (0.25 * np.log(2)), 0, 1)
    vis = np.stack([grey, np.clip(grey + heat, 0, 1), grey], axis=2)
    cv2.imwrite(path_out, (vis[:, :, ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])


def export_raw(st, raw_path, out_dir, fmt="tiff", corrected=None):
    """Write the corrected RAW analysis `st`: TIFF + JPEG (default) or DNG, plus the correction map.
    Returns the written paths (empty for a clean frame)."""
    if not st.banded:
        return []
    corrected = correct_raw(st) if corrected is None else corrected
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, os.path.splitext(os.path.basename(raw_path))[0] + SUFFIX)
    if fmt == "dng":
        written = [unique_path(stem + ".dng")]
        write_dng(st.raw, corrected, st.blk, written[0])
    else:
        written = [unique_path(stem + ".tif"), unique_path(stem + ".jpg")]
        write_tiff_jpeg(raw_path, corrected, st.blk, *written)
    if any(os.path.abspath(w) == os.path.abspath(raw_path) for w in written):
        raise RuntimeError("refusing to write over the input")
    written.append(unique_path(stem + "_map.jpg"))
    write_raw_map(st, written[-1])
    return written


def process_raw(path, out_dir, cfg, dry_run=False, fmt="tiff"):
    st = analyze_raw(path, cfg)
    rep = Report(file=path, banded=st.banded, lines=[asdict(l) for l in st.lines])
    if not dry_run and rep.banded:
        rep.output = export_raw(st, path, out_dir or os.path.dirname(os.path.abspath(path)), fmt)[0]
    return rep


# ------------------------------------------------------------------ image outputs
def resolve_axis(path, axis):
    """auto: landscape file -> bands along rows; portrait export -> along columns."""
    if axis != "auto":
        return axis
    import cv2
    h, w = cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_8).shape[:2]
    return "rows" if w >= h else "cols"


def process_image(path, out_dir, cfg, axis="auto", dry_run=False, quality=95):
    import cv2
    st = analyze_image(path, cfg, resolve_axis(path, axis))
    rep = Report(file=path, banded=st.banded, lines=[asdict(l) for l in st.lines])
    if dry_run or not rep.banded:
        return rep
    res = linear_to_srgb(correct_image(st))
    gmap = np.max(np.abs(np.stack(st.gain_maps)), axis=0)
    base = st.img
    if st.axis == "cols":
        res, gmap, base = res.transpose(1, 0, 2), gmap.T, base.transpose(1, 0, 2)
    out_dir = out_dir or os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + SUFFIX)
    if st.bits == 16:
        o = unique_path(stem + ".tif")
        cv2.imwrite(o, (res[:, :, ::-1] * 65535 + 0.5).astype(np.uint16))
    else:
        o = unique_path(stem + ".jpg")
        cv2.imwrite(o, (res[:, :, ::-1] * 255 + 0.5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality])
    grey = (0.35 * base.mean(axis=2))[:, :, None].repeat(3, axis=2)          # correction map
    vis = grey.copy()
    vis[:, :, 1] = np.clip(grey[:, :, 1] + np.clip(gmap / (0.25 * np.log(2)), 0, 1), 0, 1)
    cv2.imwrite(unique_path(stem + "_map.jpg"), (vis[:, :, ::-1] * 255).astype(np.uint8),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    rep.output = o
    return rep
