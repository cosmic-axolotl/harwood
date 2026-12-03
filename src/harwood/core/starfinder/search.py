"""Finding presumed stars and the background under them: StarFinder's search_objects,
all_max, max_search, estimate_background, image_background, median_filter and resample.
"""

from __future__ import annotations

import numpy as np

from . import arrays, idl
from .idl import F4


def all_max(a, box=3, four=False):
    """ALL_MAX: the pixels higher than each of their neighbours in a box (8 of them, or 4
    with FOUR), the image's edge padded with zeros -> (x, y), in subscript order."""
    a = np.asarray(a)
    sy, sx = a.shape
    e = box // 2
    ext, _ = arrays.extend_array(a, sx + 2 * e, sy + 2 * e)
    m = np.ones(ext.shape, dtype=bool)
    for dx in range(-e, e + 1):
        for dy in range(-e, e + 1):
            check = abs(dx) != abs(dy) if four else (dx != 0 or dy != 0)
            if check:
                m &= ext > idl.shift(ext, dx, dy)
    w = np.flatnonzero(m[e:e + sy, e:e + sx])
    return w % sx, w // sx


def max_search(a, threshold, x0=None, y0=None, max_dist=None, nearest=False,
               maximum=False, sorted_=False, four=False):
    """MAX_SEARCH: the relative maxima above Threshold (a scalar or an image), the nearest
    to (x0, y0) or the highest when asked -> (n, x, y, i); n = 0 and -1s when none."""
    a = np.asarray(a)
    check_dist = max_dist is not None and x0 is not None and y0 is not None
    select_nearest = nearest and x0 is not None and y0 is not None
    x, y = all_max(a, four=four)
    n = x.size
    found = n != 0
    if found:
        i = a[y, x]
        if check_dist or select_nearest:
            d = arrays.distance(x0, y0, x, y)
            if check_dist:
                w = d <= max_dist
                n = int(w.sum())
                found = n != 0
                if found:
                    d, x, y, i = d[w], x[w], y[w], i[w]
            if found and select_nearest:
                w = d <= d.min()
                n = int(w.sum())
                found = n != 0
                if found:
                    d, x, y, i = d[w], x[w], y[w], i[w]
        if found and maximum:
            w = i >= i.max()
            x, y, i = x[w], y[w], i[w]
    if found:
        t = np.asarray(threshold)
        w = i > (t[y, x] if t.ndim == 2 else t.ravel()[0])
        n = int(w.sum())
        if n:
            x, y, i = x[w], y[w], i[w]
    if not found or n == 0:
        return 0, np.array([-1]), np.array([-1]), np.array([-1], dtype=F4)
    if sorted_:
        s = idl.reverse(idl.sort(i))
        x, y, i = x[s], y[s], i[s]
    return n, x, y, i


def resample(f, n_sub):
    """RESAMPLE as SEARCH_OBJECTS calls it: Array binned by n_sub (REBIN), the rest cut."""
    nsub = idl.iround(n_sub)
    sx, sy = arrays.dims(f)
    ax, ay = (sx // nsub) * nsub, (sy // nsub) * nsub
    a = np.asarray(f)[:ay, :ax]
    return idl.rebin(a, sx // nsub, sy // nsub)


_SMOOTH = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=F4)


def search_objects(image, threshold, background=None, pre_smooth=False, minif=None,
                   four=False):
    """SEARCH_OBJECTS: the relative maxima above background + threshold, smoothed first with
    PRE_SMOOTH -> (n, x, y, i), sorted by decreasing i = image - background."""
    ima = np.asarray(image)
    bkg = F4(0) if background is None else background
    low = bkg + threshold
    if pre_smooth:
        if minif is not None:
            ima = resample(ima, minif)
            if np.ndim(low) == 2:
                low = resample(low, minif)
        else:
            mask = _SMOOTH / idl.total(_SMOOTH)
            ima = idl.convol_edge_truncate(ima, mask)
            if np.ndim(low) == 2:
                low = idl.convol_edge_truncate(np.asarray(low, dtype=F4), mask)
    x, y = all_max(ima, four=four)
    if x.size == 0:
        return 0, x, y, np.zeros(0, F4)
    keep = ima[y, x] > (low[y, x] if np.ndim(low) == 2 else low)
    x, y = x[keep], y[keep]
    if x.size == 0:
        return 0, x, y, np.zeros(0, F4)
    if pre_smooth and minif is not None:
        x = x * idl.iround(minif)
        y = y * idl.iround(minif)
    i = (np.asarray(image) - bkg)[y, x] if np.ndim(bkg) else (np.asarray(image) - bkg)[y, x]
    s = idl.reverse(idl.sort(i))
    return x.size, x[s], y[s], i[s]


def median_filter(a, box):
    """MEDIAN_FILTER: the median in a box, the box cut at the edges (where IDL's MEDIAN
    leaves the pixels alone) -- the even counts there give the upper middle value."""
    a = np.asarray(a)
    sx, sy = arrays.dims(a)
    b = max(idl.iround(box), 1)
    w = b // 2
    if 2 * w + 1 > min(sx, sy):
        return a
    filtered = idl.median_width(a, 2 * w + 1)
    j = np.arange(sx)
    i = np.arange(sy)
    lo_j, up_j = np.maximum(j - w, 0), np.minimum(j + w, sx - 1)
    lo_i, up_i = np.maximum(i - w, 0), np.minimum(i + w, sy - 1)

    def cell(ii, jj):
        filtered[ii, jj] = idl.median(a[lo_i[ii]:up_i[ii] + 1, lo_j[jj]:up_j[jj] + 1])

    for ii in range(0, w):
        for jj in range(sx):
            cell(ii, jj)
    for ii in range(sy - w, sy):
        for jj in range(sx):
            cell(ii, jj)
    for ii in range(w, sy - w):
        for jj in range(0, w):
            cell(ii, jj)
    for ii in range(w, sy - w):
        for jj in range(sx - w, sx):
            cell(ii, jj)
    return filtered


def image_background(image, sampling_step, sky_medbox=None, cubic=None):
    """IMAGE_BACKGROUND: the median of each box of a grid sampling_step wide (the mean of
    the two middle values when even), median-filtered in 3 x 3 (SKY_MEDBOX), and brought
    back to the image's size by REBIN, or CONGRID with CUBIC."""
    image = np.asarray(image)
    sx0, sy0 = arrays.dims(image)
    step = idl.iround(sampling_step)
    box = max(3 if sky_medbox is None else sky_medbox, 3)
    sx = (sx0 // step + 1) * step
    sy = (sy0 // step + 1) * step
    ima, off = arrays.extend_array(image, sx, sy)
    lo = off
    up = [lo[0] + sx0 - 1, lo[1] + sy0 - 1]
    nx, ny = sx // step, sy // step
    x, _, _ = arrays.sampling_grid(nx, step)
    y, _, _ = arrays.sampling_grid(ny, step)
    half = F4(step) / F4(2)
    lx = np.maximum(idl.iround(x - half), lo[0])
    ux = np.minimum(idl.iround(x + half), up[0])
    ly = np.maximum(idl.iround(y - half), lo[1])
    uy = np.minimum(idl.iround(y + half), up[1])
    b = np.zeros((ny, nx), dtype=F4)
    for i in range(ny):
        for j in range(nx):
            b[i, j] = idl.median(ima[ly[i]:uy[i] + 1, lx[j]:ux[j] + 1], even=True)
    b = median_filter(b, box)
    if b.size > 1:
        b = (idl.congrid(b, nx * step, ny * step, cubic=-0.5) if cubic
             else idl.rebin(b, nx * step, ny * step))
    else:
        b = np.full((ny * step, nx * step), b.ravel()[0], dtype=F4)
    return b[lo[1]:up[1] + 1, lo[0]:up[0] + 1]


def estimate_background(image, step, sky_median=False, sky_medbox=None, cubic=None):
    """ESTIMATE_BACKGROUND: IMAGE_BACKGROUND, or a median filter with SKY_MEDIAN."""
    if sky_median:
        return median_filter(image, step)
    return image_background(image, step, sky_medbox=sky_medbox, cubic=cubic)


def click_on_max(image, x, y, boxsize=11, upper=None):
    """CLICK_ON_MAX for positions given instead of clicked: each rounded to a pixel and moved
    to the maximum in a BOXSIZE box about it (not when the pixel is at UPPER or above: a
    saturated star stays where it was put), the repeats removed -> (x, y), integers."""
    from .arrays import get_max, sub_array
    from .lists import remove_coincident

    image = np.asarray(image, F4)
    threshold = F4(image.max()) + F4(1) if upper is None else F4(upper)
    xs, ys = [], []
    for xc, yc in zip(np.atleast_1d(x), np.atleast_1d(y), strict=True):
        xc, yc = idl.iround(xc), idl.iround(yc)
        if boxsize >= 2 and image[yc, xc] < threshold:
            box, lx, _, ly, _ = sub_array(image, boxsize, reference=[xc, yc])
            m = get_max(box)
            xc, yc = lx + int(m[0]), ly + int(m[1])
        xs.append(xc)
        ys.append(yc)
    if not xs:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return remove_coincident(np.array(xs, np.int64), np.array(ys, np.int64))
