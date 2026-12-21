"""CSM (Comb Shrinkage Mains): removes LED / mains flicker banding from photos taken with an
electronic shutter, working on the RAW mosaic before demosaicing.

    import csm
    st = csm.analyze_raw("IMG.ARW")          # stages: mains comb, global, local
    if st.banded:
        csm.export_raw(st, "IMG.ARW", "out/")   # TIFF + JPEG (+ correction map); fmt="dng" also works

See docs/method.md for how it works.
"""
from . import camera
from .backend import gpu_name
from .mains import MAINS_DEFAULTS
from .output import collect, export_raw, is_raw, process_image, process_raw, unique_path
from .pipeline import (DEFAULTS, Line, RawState, Report, analyze_image, analyze_mosaic, analyze_raw,
                       bayer_planes, correct_image, correct_raw, read_mosaic, shoulder_gain)
from .profiles import noise_floor_raw

__version__ = "1.0.0"
