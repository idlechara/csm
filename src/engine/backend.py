"""Array backend: CuPy on an NVIDIA GPU when available, NumPy otherwise."""
from __future__ import annotations

import numpy as np


def backend(cfg):
    """(array module, ndimage module) for cfg["gpu"]: "auto" (default), True (GPU required) or False."""
    want = cfg.get("gpu", "auto")
    if want not in (False, "false", "off", 0):
        try:
            import cupy as cp
            import cupyx.scipy.ndimage as cnd
            if cp.cuda.runtime.getDeviceCount() > 0:
                return cp, cnd
        except Exception:
            if want is True:
                raise
    import scipy.ndimage as snd
    return np, snd


def to_np(a):
    """A backend array as a NumPy array."""
    return a.get() if hasattr(a, "get") else np.asarray(a)


def gpu_name() -> str:
    """Name of the first CUDA device, or "" when there is none (or CuPy is missing)."""
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() > 0:
            name = cp.cuda.runtime.getDeviceProperties(0)["name"]
            return name.decode() if isinstance(name, bytes) else str(name)
    except Exception:
        pass
    return ""
