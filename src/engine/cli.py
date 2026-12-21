"""Command line: csm [options] FILES_OR_FOLDERS..."""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from dataclasses import asdict

from .camera import exif_info, mains_period
from .output import collect, is_raw, process_image, process_raw
from .pipeline import DEFAULTS, Report


def run_one(path, a, cfg):
    try:
        if is_raw(path):
            note = ""
            if a.period is None and not a.config_period:   # the camera's period (cameras.json), from EXIF
                model = exif_info(path)["model"]
                cfg = dict(cfg)
                cfg["mains_period"], prof = mains_period(model, a.mains)
                if prof is None:
                    note = f"unknown camera {model or '?'}: assumed the A6700 period (see csm-probe)"
            rep = process_raw(path, a.out_dir, cfg, a.dry_run, a.format)
            rep.note = rep.note or note
            return rep
        return process_image(path, a.out_dir, cfg, a.readout_axis, a.dry_run, a.quality)
    except Exception as ex:                       # keep the batch going
        return Report(file=path, banded=False, note=f"error: {ex}")


def main(argv=None):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser(prog="csm", description="Remove LED / mains flicker banding from photos.")
    ap.add_argument("paths", nargs="+", help="RAW / JPEG / TIFF files or folders")
    ap.add_argument("-o", "--out-dir", help="output folder (default: next to each input)")
    ap.add_argument("-n", "--dry-run", action="store_true", help="analyse and report only")
    ap.add_argument("-f", "--format", choices=["tiff", "dng"], default="tiff",
                    help="RAW output: tiff (16-bit sRGB + JPEG, default) or dng (experimental, keeps RAW editing)")
    ap.add_argument("--mains", type=float, choices=[50, 60], default=50, help="mains frequency (default 50 Hz)")
    ap.add_argument("--period", type=float, help="mains flicker period in sensor rows (default: from the camera "
                    "profile, A6700 = 645 at 50 Hz); 0 = search 628-665")
    ap.add_argument("--cpu", action="store_true", help="do not use the GPU")
    ap.add_argument("--readout-axis", choices=["auto", "rows", "cols"], default="auto",
                    help="exported images: rows = bands horizontal in the file; auto guesses from orientation")
    ap.add_argument("--quality", type=int, default=95, help="JPEG output quality")
    ap.add_argument("--report", default="csm_report.json", help="JSON report path")
    ap.add_argument("--config", help="JSON file overriding settings (see csm.DEFAULTS / csm.mains.MAINS_DEFAULTS)")
    a = ap.parse_args(argv)
    cfg = dict(DEFAULTS)
    if a.config:
        with open(a.config) as fh:
            cfg.update(json.load(fh))
    a.config_period = "mains_period" in cfg              # set by --config: overrides the camera profile
    if a.period is not None:
        cfg["mains_period"] = a.period or None
    if a.cpu:
        cfg["gpu"] = False
    reps = [run_one(p, a, cfg) for p in collect(a.paths)]
    with open(a.report, "w") as fh:
        json.dump([asdict(r) for r in reps], fh, indent=1)
    for r in reps:
        acc = [l for l in r.lines if l["accepted"]]
        desc = ", ".join(f"{l['kind']} {l['period_rows']:.1f}-row bands up to {l['peak_amp_stops']:.2f} st"
                         for l in acc) or (r.note if r.note.startswith("error") else "no flicker banding")
        if r.note and not r.note.startswith("error"):
            desc += f"  [{r.note}]"
        print(f"{'BANDED' if r.banded else 'clean '} {os.path.basename(r.file):28s} {desc}"
              + (f" -> {os.path.basename(r.output)}" if r.output else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
