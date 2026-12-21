"""Row profiles shared by the stages: banding is a gain that depends on the sensor row only, so
every stage starts from how the (log) brightness changes from row to row."""
from __future__ import annotations

import warnings

import numpy as np

# rows / strips with no usable block are expected (black areas, clipped lights): NaN by design
warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)


def row_log_gradient(plane, white, noise_floor, col_slice=slice(None), block=16):
    """d(y) = median over column blocks of log m(y+1) - log m(y), and a weight per row.

    m is the mean of `block` columns in one row: averaging first cuts shot noise before the log,
    and the median across blocks rejects scene edges. Blocks with a clipped or near-black pixel
    are left out. Rows with too few blocks get weight 0 (their value is interpolated).
    """
    p = plane[:, col_slice].astype(np.float32)
    h, w = p.shape
    nb = w // block
    if nb < 4:
        block, nb = 1, w
    p = p[:, :nb * block]
    m = p.reshape(h, nb, block).mean(axis=2)
    clipped = (p >= 0.97 * white).reshape(h, nb, block).any(axis=2)
    valid = (m > noise_floor) & ~clipped
    lm = np.log(np.maximum(m, 1e-3))
    diff = lm[1:] - lm[:-1]
    ok = valid[1:] & valid[:-1]
    diff[~ok] = np.nan
    n_ok = ok.sum(axis=1)
    d = np.nanmedian(diff, axis=1).astype(np.float64)
    wgt = n_ok.astype(np.float64)
    bad = (n_ok < max(4, int(0.1 * nb))) | ~np.isfinite(d)
    wgt[bad] = 0.0
    if bad.all():
        return np.zeros(h - 1), wgt
    idx = np.arange(d.size)
    d[bad] = np.interp(idx[bad], idx[~bad], d[~bad])
    return d, wgt


def strip_profiles(plane, valid, n_strips, block, trim=None):
    """Log-gain profiles p[s, y] and row weights w[s, y] for overlapping column strips (50%).

    Per strip: block means, row-to-row log differences, median (or trimmed mean) across blocks,
    integrated over rows. Returns (profiles, weights, strip centres in plane columns)."""
    H, W = plane.shape
    nb = W // block
    P = plane[:, : nb * block].reshape(H, nb, block)
    V = valid[:, : nb * block].reshape(H, nb, block)
    ok = V.all(axis=2)
    lm = np.log(np.maximum(P.mean(axis=2), 1e-6))
    D = np.where(ok[1:] & ok[:-1], lm[1:] - lm[:-1], np.nan)
    width = max(2, int(round(nb / n_strips * 2)))
    starts = np.linspace(0, nb - width, 2 * n_strips - 1).round().astype(int)
    prof = np.zeros((starts.size, H))
    wts = np.zeros((starts.size, H))
    centers = (starts + width / 2) * block
    for i, s0 in enumerate(starts):
        sub = D[:, s0:s0 + width]
        cnt = np.isfinite(sub).sum(axis=1)
        if trim is None:
            d = np.nanmedian(sub, axis=1)
        else:   # trimmed mean: keeps a fixture that lights a minority of the strip, drops edges
            lo = np.nanpercentile(sub, 100 * trim, axis=1, keepdims=True)
            hi = np.nanpercentile(sub, 100 * (1 - trim), axis=1, keepdims=True)
            d = np.nanmean(np.where((sub >= lo) & (sub <= hi), sub, np.nan), axis=1)
        good = cnt >= max(2, width // 3)
        d = np.where(good, d, 0.0)                    # unknown rows: assume no change
        prof[i, 1:] = np.cumsum(d)
        wts[i] = np.r_[good[0], good].astype(float) * np.r_[cnt[0], cnt] / width
    return prof, wts, centers


def noise_floor_raw(cfa):
    """Black-subtracted level below which a RAW pixel is mostly read noise (6 sigma, >= 8 DN)."""
    sample = cfa[::7, ::7].ravel()
    lo = sample[sample <= np.percentile(sample, 5)]
    sigma = 1.4826 * np.median(np.abs(lo - np.median(lo))) + 1.0
    return float(max(8.0, 6 * sigma))
