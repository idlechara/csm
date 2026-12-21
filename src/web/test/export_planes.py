"""Export the 4 Bayer planes of a RAW and the Python mains-stage gains, for the JS parity test.

    .venv/bin/python src/web/test/export_planes.py test_photos_raw/_DSC2696.ARW   # -> src/web/test/data/_DSC2696*
    .venv/bin/python src/web/test/export_planes.py synth                          # the benchmark's synthetic frame
"""
import json
import os
import sys

import numpy as np

import csm
import csm.mains

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))

src = sys.argv[1]
if src == "synth":
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import bench_mains
    cfa, white = bench_mains.load_base("synth")
    stem = "synth"
else:
    cfa, _, white, _ = csm.read_mosaic(src)
    stem = os.path.splitext(os.path.basename(src))[0]
planes, valids, rows, _ = csm.bayer_planes(cfa, white)
nf = csm.noise_floor_raw(cfa)
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
o = os.path.join(HERE, "data", stem)
H, W = planes[0].shape
for c, p in enumerate(planes):
    np.ascontiguousarray(p, dtype=np.float32).tofile(f"{o}_p{c}.f32")
info, gains = csm.mains.mains_pass(planes, valids, rows, {**csm.DEFAULTS, "_white": white, "_noise_floor": nf})
meta = dict(H=H, W=W, white=white, nf=nf,
            info={k: (v if isinstance(v, (int, float, str, bool, list)) else float(v)) for k, v in info.items() if not k.startswith("_")})
if gains is not None:
    lim = 2.5 * np.log(2) / 2
    for c, g in enumerate(gains):
        np.clip(g, -lim, lim).astype(np.float32).tofile(f"{o}_g{c}.f32")
json.dump(meta, open(f"{o}.json", "w"), indent=1, default=float)
print(stem, meta["info"].get("accepted"), meta["info"].get("period"), meta["info"].get("ratio_frame_low"))
