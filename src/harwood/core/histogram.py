"""The histogram of imhistogram and phistogram: sys/vops/ahgm.gx and what goes before and
after it in the two tasks.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math


def histogram(data, integer: bool, z1=None, z2=None, binwidth=None, nbins: int = 512,
              autoscale: bool = True, top_closed: bool = False,
              hist_type: str = "normal"):
    """imhistogram.x: the histogram as IRAF builds it. Returns the bin
    centres, the counts, and the final z1, z2, nbins and bin width -- or
    None when the image has no data range."""
    import numpy as np

    f32 = np.float32
    values = np.asarray(data, dtype=f32).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    lo = f32(values.min() if z1 is None else z1)
    hi = f32(values.max() if z2 is None else z2)
    if lo > hi:
        lo, hi = hi, lo
    if binwidth is not None:
        nbins = _nint(f32(f32(hi - lo) / f32(binwidth)))
        hi = f32(lo + f32(f32(nbins) * f32(binwidth)))
    if integer:
        lo_i, hi_i = _nint(lo), _nint(hi)
        if autoscale:
            nlevels = hi_i - lo_i
            nwide = max(1, _nint(f32(f32(nlevels) / f32(nbins))))
            nbins = max(1, _nint(f32(f32(nlevels) / f32(nwide))))
            hi_i = lo_i + nbins * nwide
        if lo_i == hi_i:
            return None
        lo, hi = f32(lo_i), f32(hi_i)
        ints = np.round(values).astype(np.int64)
        inside = ints[(ints >= lo_i) & (ints <= hi_i)]
        dz = f32(f32(nbins) / f32(hi_i - lo_i))
        offsets = (inside - lo_i)
        bins = (offsets if abs(dz - 1) < 2 * 1.192e-7
                else (offsets.astype(f32) * dz).astype(np.int64))
    else:
        if lo == hi:
            return None
        inside = values[(values >= lo) & (values <= hi)]
        dz = f32(f32(nbins) / f32(hi - lo))
        bins = ((inside - lo).astype(f32) if abs(dz - 1) < 2 * 1.192e-7
                else ((inside - lo).astype(f32) * dz).astype(f32)).astype(np.int64)
    counts = np.bincount(bins, minlength=nbins + 1)[:nbins + 1].astype(np.int64)
    if top_closed:
        counts[nbins - 1] += counts[nbins]
    counts = counts[:nbins]
    width = f32(f32(hi - lo) / f32(nbins))
    if hist_type == "cumulative":
        counts = np.cumsum(counts)
    elif hist_type in ("difference", "second_difference"):
        times = 1 if hist_type == "difference" else 2
        for _ in range(times):
            counts = np.append(counts[1:] - counts[:-1], 0)[:nbins]
            nbins -= 1
        shift = f32(width / f32(2)) if times == 1 else width
        lo, hi = f32(lo + shift), f32(hi - shift)
        counts = counts[:nbins]
    centres = np.empty(nbins, dtype=f32)
    start = f32(lo + f32(width / f32(2)))
    for i in range(nbins):
        centres[i] = start
        start = f32(start + width)
    return centres, counts, float(lo), float(hi), nbins, float(width)


def _nint(value) -> int:
    v = float(value)
    return int(math.floor(v + 0.5)) if v >= 0 else -int(math.floor(0.5 - v))
