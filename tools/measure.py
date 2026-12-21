#!/usr/bin/env python3
"""
measure.py - numbers, not eyeballing: how much banding CSM removes where it
should, and how much it changes where it should not.

labels.csv (one row per sample file; header required):

    file,banded,x0,y0,x1,y1[,cx0,cy0,cx1,cy1[,period]]

  file      path relative to the labels file (or absolute)
  banded    1 = banding visible in the box, 0 = clean frame (false-positive check)
  x0..y1    box where the banding is (banded=1) or any box of interest (banded=0)
  cx0..cy1  optional unlit/dark control box: correction applied there should be ~0
  period    optional true band period in readout (sensor) rows, from inspection; the
            line power at this period is always measured (labeled-hit / labeled-miss)

Coordinates are pixels of the data as stored, BEFORE any orientation flag:
  RAW  -> sensor coordinates of the visible mosaic (always landscape, rows = readout rows)
  JPEG/TIFF -> pixel coordinates of the file as stored.
Empty box fields = whole frame.

Per file and per measured line (accepted lines; for a banded file with nothing
accepted, the strongest candidate so a miss is visible):

  before_st / after_st  line power in the box at the period and its harmonics
                        2..3, as a peak-to-peak equivalent in stops, for the
                        colour plane where it stands out most above noise_st
  noise_st              same statistic just off the line (x0.8, x1.25): the floor
  removed_pct           1 - after/before (only meaningful when before >> noise)
  ctrl_mean_st / ctrl_p95_st   |applied correction| in the control box, in stops
  frame_p95_st          |applied correction| over the whole frame (false positives on clean frames)

Usage:
    python tools/measure.py --labels tools/labels.csv [--csv out/measure.csv] [--config cfg.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

import csm as db

LN2 = np.log(2)


def _box(row, keys, H, W):
    vals = [row.get(k, "") for k in keys]
    if any(v is None or str(v).strip() == "" for v in vals):
        return None if keys[0].startswith("c") else (0, 0, W, H)
    x0, y0, x1, y1 = (int(float(v)) for v in vals)
    x0, x1 = sorted((max(0, x0), min(W, x1)))
    y0, y1 = sorted((max(0, y0), min(H, y1)))
    return x0, y0, x1, y1


def line_power(plane, rows, box, period, harmonics=3):
    """Peak-to-peak equivalent (stops) of the component at `period` (readout rows)
    and its harmonics in the row profile of `plane` restricted to `box`.

    plane: 2-D linear plane; rows: readout row of each plane row; box in plane coords.
    """
    x0, y0, x1, y1 = box
    sub = plane[y0:y1, x0:x1]
    if sub.size == 0 or sub.shape[0] < 8:
        return np.nan
    prof = np.median(np.log(np.maximum(sub, 1e-6)), axis=1)
    y = rows[y0:y1]
    spacing = float(np.median(np.diff(rows)))
    prof = prof - gaussian_filter1d(prof, 1.5 * period / spacing, mode="nearest")
    amps = []
    for h in range(1, harmonics + 1):
        if period / h / spacing < 2.5:            # beyond Nyquist of this plane
            break
        z = np.mean(prof * np.exp(-2j * np.pi * h * y / period))
        amps.append(2 * abs(z))
    return float(np.sqrt(np.sum(np.square(amps))) * 2 / LN2)


def per_plane_power(planes, rows_list, box, period):
    return [line_power(p, r, box, period) for p, r in zip(planes, rows_list)]


def corr_stats(gain_maps, box):
    if gain_maps is None:
        return 0.0, 0.0
    x0, y0, x1, y1 = box
    g = np.abs(np.stack([m[y0:y1, x0:x1] for m in gain_maps])) / LN2
    if g.size == 0:
        return np.nan, np.nan
    return float(g.mean()), float(np.percentile(g, 95))


def measure_file(path, row, cfg, axis="auto"):
    if db.is_raw(path):
        st = db.analyze_raw(path, cfg)
        H, W = st.cfa.shape
        corrected = db.correct_raw(st)
        before = st.planes
        after = [np.ascontiguousarray(corrected[i::2, j::2]) for i, j in st.idx]
        rows_list = [2 * np.arange(p.shape[0], dtype=np.float64) + i for p, (i, _) in zip(st.planes, st.idx)]
        def to_plane(b):            # sensor box -> plane box
            return None if b is None else tuple(int(v) // 2 for v in b)
        names = ["R", "G1", "G2", "B"] if st.raw.raw_pattern.tolist() == [[0, 1], [3, 2]] else ["p00", "p01", "p10", "p11"]
    else:
        axis = db.output.resolve_axis(path, axis)
        st = db.analyze_image(path, cfg, axis)
        H, W = st.img.shape[:2]
        if axis == "cols":
            H, W = W, H                              # labels are in file coordinates
        before = st.planes
        cor = db.correct_image(st)
        after = [np.ascontiguousarray(cor[:, :, c]) for c in range(3)]
        rows_list = [np.arange(st.lin.shape[0], dtype=np.float64)] * 3
        def to_plane(b):            # file box -> readout-orientation box
            if b is None:
                return None
            x0, y0, x1, y1 = b
            return (y0, x0, y1, x1) if axis == "cols" else b
        names = ["R", "G", "B"]

    box = to_plane(_box(row, ["x0", "y0", "x1", "y1"], H, W))
    ctrl = to_plane(_box(row, ["cx0", "cy0", "cx1", "cy1"], H, W))
    full = (0, 0, before[0].shape[1], before[0].shape[0])
    ctrl_mean, ctrl_p95 = corr_stats(st.gain_maps, ctrl) if ctrl else (np.nan, np.nan)
    _, frame_p95 = corr_stats(st.gain_maps, full)

    acc = [l for l in st.lines if l.accepted]
    targets = [(l, "accepted") for l in acc]
    if not acc and st.lines:
        best = max(st.lines, key=lambda l: l.z)
        if best.period_rows > 0:
            targets = [(best, "missed" if row.get("banded", "0").strip() == "1" else "rejected")]
    # labeled true period (found by inspection): always measured, whatever was detected
    lp = str(row.get("period") or "").strip()
    if lp:
        lp = float(lp)
        match = [l for l in acc if abs(l.period_rows - lp) / lp < 0.05]
        truth = db.Line(period_rows=lp, snr=np.nan, coherence=match[0].coherence if match else np.nan,
                        accepted=bool(match), z=match[0].z if match else np.nan,
                        kind="labeled")
        targets = [t for t in targets if t[0] not in match] + [(truth, "labeled-hit" if match else "labeled-miss")]
    out = []
    for l, status in targets or [(None, "no candidate")]:
        r = dict(file=os.path.basename(path), labeled_banded=row.get("banded", ""), detected=st.banded,
                 status=status, kind=l.kind if l else "", period_rows=l.period_rows if l else np.nan,
                 coherence=l.coherence if l else np.nan, z=l.z if l else np.nan,
                 ctrl_mean_st=ctrl_mean, ctrl_p95_st=ctrl_p95, frame_p95_st=frame_p95)
        if l is not None:
            b = per_plane_power(before, rows_list, box, l.period_rows)
            a = per_plane_power(after, rows_list, box, l.period_rows)
            n = np.nanmean([per_plane_power(before, rows_list, box, l.period_rows * k) for k in (0.8, 1.25)], axis=0)
            k = int(np.nanargmax(np.asarray(b) / np.maximum(n, 1e-6)))   # plane where the line stands out most
            r.update(plane=names[k], before_st=b[k], after_st=a[k], noise_st=float(n[k]),
                     removed_pct=100 * (1 - a[k] / b[k]) if b[k] > 0 else np.nan)
        out.append(r)
    return out


FIELDS = ["file", "labeled_banded", "detected", "status", "kind", "period_rows", "coherence", "z", "plane",
          "before_st", "after_st", "noise_st", "removed_pct", "ctrl_mean_st", "ctrl_p95_st", "frame_p95_st"]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Measure CSM per labeled file.")
    ap.add_argument("--labels", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels.csv"))
    ap.add_argument("--csv", default="out/measure.csv")
    ap.add_argument("--config", help="JSON overriding csm.DEFAULTS")
    ap.add_argument("--readout-axis", choices=["auto", "rows", "cols"], default="auto")
    a = ap.parse_args(argv)
    cfg = dict(db.DEFAULTS)
    if a.config:
        with open(a.config) as fh:
            cfg.update(json.load(fh))
    base = os.path.dirname(os.path.abspath(a.labels))
    with open(a.labels, newline="") as fh:
        labels = list(csv.DictReader(fh))
    rows = []
    for lab in labels:
        p = lab["file"] if os.path.isabs(lab["file"]) else os.path.join(base, lab["file"])
        try:
            rows += measure_file(p, lab, cfg, a.readout_axis)
        except Exception as ex:
            rows.append(dict(file=os.path.basename(p), labeled_banded=lab.get("banded", ""), status=f"error: {ex}"))
    os.makedirs(os.path.dirname(os.path.abspath(a.csv)), exist_ok=True)
    with open(a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    def f(v, d=3):
        return "   -  " if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"
    print(f"{'file':24s} lab det status       kind   period  coh    plane before  after  noise  removed | ctrl mean/p95  frame p95")
    for r in rows:
        print(f"{r['file'][:24]:24s} {str(r.get('labeled_banded','')):3s} {('Y' if r.get('detected') else 'n'):3s} "
              f"{r.get('status','')[:12]:12s} {r.get('kind',''):7s} {f(r.get('period_rows'),1):>6s} {f(r.get('coherence'),2):>5s}  "
              f"{r.get('plane',''):5s} {f(r.get('before_st')):>6s} {f(r.get('after_st')):>6s} {f(r.get('noise_st')):>6s} "
              f"{f(r.get('removed_pct'),0):>6s}% | {f(r.get('ctrl_mean_st'))}/{f(r.get('ctrl_p95_st'))}  {f(r.get('frame_p95_st'))}")
    fps = {r["file"] for r in rows if str(r.get("labeled_banded")).strip() == "0" and r.get("detected")}
    miss = {r["file"] for r in rows if str(r.get("labeled_banded")).strip() == "1" and not r.get("detected")}
    nb = sum(str(l.get("banded")).strip() == "0" for l in labels)
    print(f"\nfalse positives: {len(fps)}/{nb} clean files   misses: {len(miss)}/{len(labels) - nb} banded files   -> {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
