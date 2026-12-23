"""The PSF from the field's own stars: StarFinder's psf_extract (psf_clean), superpose_stars
(clean_extract), sub_arrays, stack_combine, peak_fwhm, radial_dist, repair_saturated
(match_replace), halo_smooth and the support's post-processing (circ_mask and image_core,
XImage_Support's two operations).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import arrays, fitting, idl, search, shift
from .idl import F4
from .lists import compare_lists
from .model import image_model


def radial_dist(x_size, y_size, x_center, y_center):
    """RADIAL_DIST: each pixel's distance from (x_center, y_center)."""
    zx = idl.findgen(x_size) - F4(x_center)
    zy = idl.findgen(y_size) - F4(y_center)
    d = idl.outer(zx, np.ones(y_size, np.int16)) ** 2
    d = d + idl.outer(np.ones(x_size, np.int16), zy) ** 2
    return np.sqrt(d).astype(F4)


def peak_fwhm(array, x=None, y=None, mag=1, cubic=False):
    """PEAK_FWHM: the FWHM of a peak in a large array, measured in a box three times as wide
    as the width found, grown until it holds it."""
    ref = [idl.iround(x), idl.iround(y)] if x is not None and y is not None \
        else arrays.get_max(array)
    fw = F4(3)
    while True:
        siz = idl.iround(F4(3) * fw)
        peak, *_ = arrays.sub_array(array, siz, reference=ref)
        fw = arrays.fwhm(peak)
        if siz >= idl.iround(F4(3) * fw):
            break
    return arrays.fwhm(peak, mag=mag, cubic=cubic)


def sub_arrays(array, x, y, boxsize):
    """SUB_ARRAYS: a box about each (x, y) -> (stack (n, box, box), masks): where a box meets
    the edge, its pixels are placed so that (x, y) stays at the centre and the mask says
    which are data."""
    n = np.size(x)
    stack = np.zeros((n, boxsize, boxsize), F4)
    masks = np.zeros((n, boxsize, boxsize), np.uint8)
    for k in range(n):
        xk, yk = np.ravel(x)[k], np.ravel(y)[k]
        box, lx, ux, ly, uy = arrays.sub_array(array, boxsize, reference=[xk, yk])
        offset = [int(np.trunc(boxsize // 2 - (xk - lx))),      # IDL truncates a float shift
                  int(np.trunc(boxsize // 2 - (yk - ly)))]
        big, _ = arrays.extend_array(box, boxsize, boxsize, no_off=True)
        stack[k] = idl.shift(big, offset[0], offset[1])
        lo = offset
        up = [lo[0] + ux - lx, lo[1] + uy - ly]
        masks[k, lo[1]:up[1] + 1, lo[0]:up[0] + 1] = 1
    return stack, masks


def stack_combine(stack, mask=None, weights=None, avgtype=0):
    """STACK_COMBINE: the frames' weighted mean (avgtype 0, the masks not used), or pixel by
    pixel over the frames the masks accept, their minimum (1) or median (2, the mean of the
    two middle values when even; each value repeated by its rounded weight when weighted)."""
    stack = np.asarray(stack)
    if stack.ndim != 3:
        return stack
    n_frames, s1, s0 = stack.shape
    weighted = weights is not None and np.min(weights) > 0
    w = np.asarray(weights, F4) if weighted else np.ones(n_frames, np.int16)
    w = (w / idl.total(w)).astype(F4)
    if weighted and avgtype == 2:
        w = idl.iround(w / w.min())
    if avgtype == 0:
        m = np.zeros((s1, s0), F4)
        for n in range(n_frames):                    # TOTAL over the third dimension
            m = (m + (w[n] * stack[n]).astype(F4)).astype(F4)
        return m
    m = np.zeros((s1, s0), stack.dtype)
    for i in range(s1):
        for j in range(s0):
            sl_ = stack[:, i, j]
            w_ji = w
            n = n_frames
            if mask is not None:
                accept = np.flatnonzero(np.asarray(mask)[:, i, j] != 0)
                n = accept.size
                if n:
                    sl_ = sl_[accept]
                    w_ji = w_ji[accept]
            if avgtype == 2 and weighted and n:
                sl_ = np.repeat(sl_, w_ji)
            if n:
                m[i, j] = sl_.min() if avgtype == 1 else idl.median(sl_, even=True)
    return m


def clean_extract(image, x_psf, y_psf, siz, stars, x_stars, y_stars, f_stars, psf,
                  interp_type="I", sv_par=None):
    """CLEAN_EXTRACT: each PSF star's box from the image with every known star but itself
    taken out (SV_PAR: the bounds of the regions when psf is a stack)."""
    sy, sx = image.shape
    n = np.size(x_psf)
    stack = np.zeros((n, siz, siz), F4)
    masks = np.zeros((n, siz, siz), np.uint8)
    for k in range(n):
        c = compare_lists([np.ravel(x_psf)[k]], [np.ravel(y_psf)[k]], x_stars, y_stars)
        w = c.sub2c
        back = image_model(c.x2c, c.y2c, np.asarray(f_stars)[w], sx, sy, psf,
                           interp_type=interp_type, **(sv_par or {}))
        st, mk = sub_arrays((image - stars + back).astype(F4), [np.ravel(x_psf)[k]],
                            [np.ravel(y_psf)[k]], siz)
        stack[k] = st[0]
        masks[k] = mk[0]
    return stack, masks


def superpose_stars(image, x, y, siz, no_sub_pix=False, noise_level=None, saturation=None,
                    max_norm=False, rad_norm=None, weighted=False, stars=None, psf=None,
                    x_stars=None, y_stars=None, fluxes=None, local_bkg=False,
                    centroid_box=None, avgtype=0, interp_type="I", sv_par=None):
    """SUPERPOSE_STARS: the stars' boxes centred to a fraction of a pixel (centroider),
    normalized (to their total, to the total within RAD_NORM, or to their peak) and combined
    (stack_combine); the pixels above SATURATION left out."""
    image = np.asarray(image, F4)
    if stars is not None and psf is not None and x_stars is not None and fluxes is not None:
        stack, masks = clean_extract(image, x, y, siz, stars, x_stars, y_stars, fluxes, psf,
                                     interp_type, sv_par)
    else:
        stack, masks = sub_arrays(image, x, y, siz)
    var_satur = saturation is not None and np.ndim(saturation) == 2 and \
        np.shape(saturation) == image.shape
    if var_satur:
        satur_stack, _ = sub_arrays(np.asarray(saturation, F4), x, y, siz)
    nframes = stack.shape[0]
    if local_bkg:
        wbkg = np.flatnonzero(radial_dist(siz, siz, siz // 2, siz // 2).ravel() > siz // 2)
        one = arrays.plane(F4(1), F4(0), F4(0), siz, siz).ravel()
        xp = arrays.plane(F4(0), F4(1), F4(0), siz, siz)
        yp = arrays.plane(F4(0), F4(0), F4(1), siz, siz)
        a = np.vstack([one[wbkg], xp.ravel()[wbkg], yp.ravel()[wbkg]]).T   # IDL [3, npix]
        ainv, _ = fitting.ginv(a.astype(F4))
        for n in range(nframes):
            c = (ainv.astype(np.float64) @ stack[n].ravel()[wbkg].astype(np.float64))
            c = c.astype(F4)
            stack[n] = (stack[n] - (c[0] + c[1] * xp + c[2] * yp)).astype(F4)
    if not no_sub_pix:
        for n in range(nframes):
            stack[n], _, _ = shift.centroider(stack[n], xc=siz // 2, yc=siz // 2,
                                              box=centroid_box, interp_type=interp_type)
    w = None
    if weighted:
        w = np.array([np.sqrt(max(stack[n, siz // 2, siz // 2], 0)) for n in range(nframes)],
                     F4)
    if saturation is not None:
        satur = saturation
        for n in range(nframes):
            if var_satur:
                satur = satur_stack[n]
            masks[n] = masks[n] & (stack[n] <= satur)
    if noise_level is not None:
        for n in range(nframes):
            core, _ = arrays.image_core((arrays.binary_array(stack[n], noise_level)
                                         * stack[n]).astype(F4), F4(1e-12), x=siz // 2,
                                        y=siz // 2)
            stack[n] = core
    if rad_norm:
        peak = radial_dist(siz, siz, siz // 2, siz // 2).ravel() <= rad_norm
    for n in range(nframes):
        if max_norm:
            stack[n] = (stack[n] / stack[n, siz // 2, siz // 2]).astype(F4)
        elif rad_norm:
            stack[n] = (stack[n] / idl.total(stack[n].ravel()[peak])).astype(F4)
        else:
            stack[n] = (stack[n] / idl.total(stack[n])).astype(F4)
    if nframes == 1:
        return (stack[0] * masks[0]).astype(F4)
    return stack_combine(stack, mask=masks, weights=w, avgtype=avgtype)


def psf_clean(image, psf, x, y, fitbox, interp_type="I"):
    """PSF_CLEAN: the secondary sources (x, y) fitted one by one and taken out."""
    clean = np.asarray(image, F4).copy()
    sy, sx = clean.shape
    fitting_psf, *_ = arrays.sub_array(psf, 2 * fitbox)
    reference_pix = [psf.shape[1] // 2, psf.shape[0] // 2]
    fit_data: list = []
    model_data: list = []
    for n in range(np.size(x)):
        xn, yn = np.ravel(x)[n], np.ravel(y)[n]
        sub, lx, _, ly, _ = arrays.sub_array(clean, fitbox, reference=[xn, yn])
        res = fitting.fitstars(sub, fitting_psf, F4(xn - lx), F4(yn - ly), psf_data=fit_data,
                               interp_type=interp_type)
        if res.fit_error >= 0:
            clean = (clean - image_model(res.x + lx, res.y + ly, res.f, sx, sy, psf,
                                         model_data, ref_pix=reference_pix,
                                         interp_type=interp_type)).astype(F4)
    return clean


@dataclass
class Extracted:
    psf: np.ndarray
    psf_fwhm: float
    background: np.ndarray
    image: np.ndarray            #: the image, its saturated stars repaired
    x: np.ndarray                #: the PSF stars, the repaired ones first, refined
    y: np.ndarray


def psf_extract(x, y, image, psf_size, x_secondary=None, y_secondary=None, background=None,
                nobackground=False, n_fwhm_back=5, n_fwhm_fit=2, iter_=2, upper_level=None,
                rad_norm=None, nonorm=False, avgtype=0, n_fwhm_match=1, n_width=3,
                mag_fac=2, stars=None, psf_stars=None, x_stars=None, y_stars=None,
                fluxes=None, interp_type="I", noise_level=None, sv_par=None) -> Extracted:
    """PSF_EXTRACT: the PSF as the combination of the stars (x, y), the background taken
    out, the secondary sources (x_secondary, y_secondary) fitted and subtracted, the
    saturated stars (peak at or above UPPER_LEVEL) repaired with the PSF first found and
    added to it. With the known stars (STARS, their image, PSF_STARS the PSF it was made
    with, SV_PAR its regions when it is a stack, X_STARS, Y_STARS, FLUXES) each PSF star's
    neighbours are taken out first."""
    image = np.asarray(image, F4).copy()
    x = np.atleast_1d(np.asarray(x)).copy()
    y = np.atleast_1d(np.asarray(y)).copy()
    xi, yi = x.astype(np.int64), y.astype(np.int64)          # IDL truncates subscripts
    x_unsat, y_unsat = x, y
    peaks = image[yi, xi]
    if upper_level is not None:
        w = peaks < upper_level
        if not w.any():
            raise ValueError("select at least one star below the saturation level")
        x_unsat, y_unsat, peaks = x_unsat[w], y_unsat[w], peaks[w]
    k = int(np.argmax(peaks))
    x0, y0 = x_unsat[k], y_unsat[k]
    psf_fwhm = peak_fwhm(image, x=x0, y=y0, mag=3, cubic=True)
    sy, sx = image.shape
    if nobackground:
        background = np.zeros((sy, sx), F4)
    elif background is None:
        backbox = idl.iround(F4(n_fwhm_back) * psf_fwhm)
        background = search.estimate_background(image, backbox, cubic=True)
    background = np.asarray(background, F4)
    if not nobackground:
        psf_fwhm = peak_fwhm((image - background).astype(F4), x=x0, y=y0, mag=3, cubic=True)
    rad = F4(rad_norm) * psf_fwhm if rad_norm is not None else None
    kw = dict(rad_norm=rad, centroid_box=idl.iround(psf_fwhm), avgtype=avgtype,
              interp_type=interp_type, stars=stars, psf=psf_stars, x_stars=x_stars,
              y_stars=y_stars, fluxes=fluxes, noise_level=noise_level, sv_par=sv_par)

    def superpose(img, xs, ys, **more):
        return superpose_stars((img - background).astype(F4), xs, ys, psf_size,
                               **dict(kw, **more))

    psf = superpose(image, x_unsat, y_unsat)
    if x_secondary is None or y_secondary is None:
        iter_ = 0
    fitbox = idl.iround(F4(n_fwhm_fit) * psf_fwhm)
    clean_image = image
    for _ in range(iter_):
        clean_image = psf_clean(image, psf, x_secondary, y_secondary, fitbox, interp_type)
        psf = superpose(clean_image, x_unsat, y_unsat)
    psf_fwhm = arrays.fwhm(psf, mag=3, cubic=True)
    if upper_level is not None:
        sat = image[yi, xi] >= upper_level
        if sat.any():
            # Of the type x and y came in: IDL's repair_saturated writes the refined
            # positions back into them (x[n] = x_n), which truncates when they are integers.
            x_satur, y_satur = x[sat].copy(), y[sat].copy()
            image, clean_image = repair_saturated(image, clean_image, background, psf,
                                                  psf_fwhm, x_satur, y_satur, upper_level,
                                                  n_fwhm_match, n_width, mag_fac,
                                                  interp_type)
            x = np.concatenate([x_satur, x_unsat])
            y = np.concatenate([y_satur, y_unsat])
            psf = superpose(clean_image, x, y,
                            saturation=(F4(upper_level) - background).astype(F4))
            psf_fwhm = arrays.fwhm(psf, mag=3, cubic=True)
    if not nonorm:
        psf = (psf / idl.total(psf)).astype(F4)
    return Extracted(psf, psf_fwhm, background, image, x, y)


@dataclass
class SvExtracted:
    stack: np.ndarray            #: (nx * ny, size, size), x fastest
    sv_par: dict                 #: the regions' bounds: lx, ux, ly, uy
    nstars: np.ndarray           #: the stars combined in each region
    psf_fwhm: np.ndarray


class NoStarInRegion(ValueError):
    """A region without a PSF star: `region` is its (column, row), 0-based."""

    def __init__(self, region):
        self.region = region
        super().__init__(f"No star in sub-region {region[0]}, {region[1]}")


def svpsf_extract(image, background, threshold, nx, ny, psf_size, smoothbox=3, searchbox=3,
                  nstar=20, satur_lev=None, norm_rad=3, noise_level=None, ccthreshold=None,
                  x_stars=None, y_stars=None, fluxes=None, stars=None, psf_stars=None,
                  sv_par_in=None, overlap=True, interp_type="I") -> SvExtracted:
    """SVPSF_EXTRACT: the image in nx x ny regions and the PSF of each, the median of its
    NSTAR brightest stars above THRESHOLD: the peaks of the image (its median over SMOOTHBOX
    less the background, each the maximum of a SEARCHBOX box) or the positions X_STARS,
    Y_STARS. With FLUXES, STARS (their image) and PSF_STARS (the PSF of that image, and
    SV_PAR_IN when a stack) too, each star's neighbours are taken out first.

    SEARCHBOX left out is 3, as in IDL (its header says 9). The bounds returned are
    ARRAY_PARTITION's with OVERLAP, which PICK_REGION needs; IDL's SVPSF_EXTRACT returns them
    without (OVERLAP=False here), and STARFINDER then takes for the stars in the last pixel
    of each region the PSF of another. The PSFs are the same either way."""
    image = np.asarray(image, F4)
    background = np.asarray(background, F4)
    sy, sx = image.shape
    if x_stars is not None and y_stars is not None:
        x = np.clip(np.atleast_1d(idl.iround(x_stars)), 0, sx - 1)
        y = np.clip(np.atleast_1d(idl.iround(y_stars)), 0, sy - 1)
    else:
        x, y = search.all_max(search.median_filter((image - background).astype(F4),
                                                   smoothbox), box=searchbox)
    f = (image[y, x] - background[y, x]).astype(F4)
    keep = f > F4(threshold)
    if satur_lev is not None:
        keep &= image[y, x] < F4(satur_lev)
    x, y, f = x[keep], y[keep], f[keep]
    lx, ux = arrays.array_partition(sx, nx)
    ly, uy = arrays.array_partition(sy, ny)
    stack = np.zeros((nx * ny, psf_size, psf_size), F4)
    counts = np.zeros(nx * ny, np.int64)
    fwhms = np.zeros(nx * ny, F4)
    for i in range(ny):
        for j in range(nx):
            w = np.flatnonzero((x > lx[j]) & (x < ux[j]) & (y > ly[i]) & (y < uy[i]))
            if w.size == 0:
                raise NoStarInRegion((j, i))
            w = w[idl.reverse(idl.sort(f[w]))[:nstar]]
            e = psf_extract(x[w], y[w], image, psf_size, background=background,
                            rad_norm=norm_rad, avgtype=2, noise_level=noise_level,
                            nonorm=True, stars=stars, psf_stars=psf_stars, x_stars=x_stars,
                            y_stars=y_stars, fluxes=fluxes, sv_par=sv_par_in,
                            interp_type=interp_type)
            p = e.psf
            if ccthreshold is not None:
                p, _ = arrays.image_core(p, F4(ccthreshold), x=psf_size // 2,
                                         y=psf_size // 2)
            k = i * nx + j
            stack[k] = (p / idl.total(p)).astype(F4)
            counts[k], fwhms[k] = w.size, e.psf_fwhm
    if overlap:
        lx, ux = arrays.array_partition(sx, nx, overlap=True)
        ly, uy = arrays.array_partition(sy, ny, overlap=True)
    return SvExtracted(stack, {"lx": lx, "ux": ux, "ly": ly, "uy": uy}, counts, fwhms)


def match_replace(image, template, x, y, box, search_box, upper_surface, mag_fac=2,
                  interp_type="I"):
    """MATCH_REPLACE: the saturated core of the star at (x, y) replaced with the template,
    placed where it correlates best with the unsaturated wings and scaled to them; in place
    -> (x, y) refined."""
    star, lx, ux, ly, uy = arrays.sub_array(image, box + 2 * (search_box // 2),
                                            reference=[x, y])
    star_ref = [x - lx, y - ly]
    temp_ref = arrays.get_max(template)
    upper = upper_surface[ly:uy + 1, lx:ux + 1]
    mag = idl.iround(max(mag_fac, 1))
    templates = dx = dy = None
    if mag > 1:
        templates, dx, dy = shift.shifted_templates(template, mag, interp_type=interp_type)
    wc = np.flatnonzero((star >= upper).ravel())
    x_core, y_core = arrays.subs_to_coord(wc, star.shape[1])
    _, xo, yo = shift.correlate_max(star, template, star_ref[0], star_ref[1], search_box,
                                    xt=temp_ref[0], yt=temp_ref[1], x_bad=x_core,
                                    y_bad=y_core, templates=templates, dx=dx, dy=dy)
    if mag > 1:
        dx_opt = idl.iround(mag * (xo - idl.iround(xo)))
        dy_opt = idl.iround(mag * (yo - idl.iround(yo)))
        w = np.flatnonzero((idl.iround(mag * dx) == dx_opt) & (idl.iround(mag * dy) == dy_opt))
        temp = templates[w[0]]
    else:
        temp = template
    star, temp, lxs, uxs, lys, uys, *_ = arrays.extract_overlap(
        star, temp, [idl.iround(xo), idl.iround(yo)], temp_ref)
    star = star.copy()
    xo, yo = xo + lx, yo + ly
    lx, ly = lx + lxs, ly + lys
    upper = upper[lys:uys + 1, lxs:uxs + 1]
    w = star < upper
    scale = idl.total(temp[w] * star[w]) / idl.total(temp[w] ** 2)
    w = star >= upper
    star[w] = scale * temp[w]
    image[ly:ly + star.shape[0], lx:lx + star.shape[1]] = star
    return xo, yo


def repair_saturated(image, clean_image, background, psf, psf_fwhm, x, y, upper_lev,
                     n_fwhm_match=1, n_width=3, mag_fac=2, interp_type="I"):
    """REPAIR_SATURATED: each saturated star's core replaced with the PSF scaled to its
    wings (match_replace), the secondary sources kept aside -> (image, clean_image), both
    repaired; x and y refined in place."""
    sec_sources = (image - clean_image).astype(F4)
    clean = (clean_image - background).astype(F4)
    upper_surf = (F4(upper_lev) - background - sec_sources).astype(F4)
    for n in range(np.size(x)):
        width = arrays.peak_width(clean, mag=1, x=x[n], y=y[n], abs_threshold=upper_surf)
        box = min(idl.iround(F4(n_width) * width), min(psf.shape))
        search_box = idl.iround(F4(n_fwhm_match) * psf_fwhm)
        x[n], y[n] = match_replace(clean, psf, x[n], y[n], box, search_box, upper_surf,
                                   mag_fac, interp_type)
    clean = (clean + background).astype(F4)
    return (clean + sec_sources).astype(F4), clean


def angle(x0, y0, x, y):
    """ANGLE: each point's position angle about (x0, y0), in [0, 2 pi)."""
    x = np.asarray(x)
    y = np.asarray(y)
    a = (x.astype(F4) - x).astype(F4)
    dx = (x - F4(np.ravel(x0)[0])).astype(F4)
    dy = (y - F4(np.ravel(y0)[0])).astype(F4)
    pi = F4(np.pi)
    a[(dx == 0) & (dy != 0)] = pi / F4(2)
    nz = dx != 0
    a[nz] = np.arctan(dy[nz] / dx[nz])
    a = (a + ((dx < 0) | ((dx == 0) & (dy < 0))).astype(np.uint8) * pi).astype(F4)
    a[a < 0] = a[a < 0] + F4(2) * pi
    a[a == F4(2) * pi] = 0
    return a


def halo_smooth(image, r0, pad_0=False, r_width=None, a_width=None, r_exp=2, a_exp=3):
    """HALO_SMOOTH: beyond radius r0 from the peak, each pixel replaced with the median of a
    neighbourhood that widens with the distance, radially and in azimuth."""
    image = np.asarray(image, F4)
    if image.ndim != 2:
        return image
    sy, sx = image.shape
    smooth = image.copy()
    if pad_0:
        sx, sy = 2 * sx, 2 * sy
        smooth, _ = arrays.extend_array(smooth, sx, sy)
    saved = smooth.copy()
    rw = F4(r0) / F4(2) if r_width is None else r_width
    aw = F4(np.pi) / F4(8) if a_width is None else a_width
    rad_coeff = rw
    azi_coeff = F4(2) * F4(r0) * F4(aw)
    x0, y0 = arrays.get_max(smooth)
    xg = idl.outer(idl.findgen(sx), np.ones(sy, np.int16))
    yg = idl.outer(np.ones(sx, np.int16), idl.findgen(sy))
    r_distance = idl.iround(arrays.distance(x0, y0, xg, yg)).ravel()
    azi = angle(x0, y0, xg, yg).ravel()
    flat_saved = saved.ravel()
    out = smooth.ravel()
    pi2 = F4(2) * F4(np.pi)
    r = r0                     # IDL's FOR keeps r0's type: a fractional r0 matches nothing
    while r <= r_distance.max():
        wr = np.flatnonzero(r_distance == r)
        r_now = r
        r = r + 1
        if wr.size == 0:
            continue
        base = F4(r_now) / (F4(2.0) * F4(r0))
        w = F4(rad_coeff * base ** F4(r_exp))
        ell = F4(F4(azi_coeff * base ** F4(a_exp)) / F4(r_now))
        rad_range = np.abs(r_distance - r_now) <= w / F4(2)
        for k in wr:
            delta = np.abs(azi - azi[k])
            azi_range = (delta <= ell / F4(2)) | (pi2 - delta <= ell / F4(2))
            neigh = np.flatnonzero(rad_range & azi_range)
            out[k] = idl.median(flat_saved[neigh], even=True)
    smooth = out.reshape(sy, sx)
    if pad_0:
        smooth, *_ = arrays.sub_array(smooth, sx // 2, sy // 2)
    return smooth


def support(psf, radius=None, threshold=None):
    """XImage_Support's post-processing: a circular mask of the radius about the peak, then
    the principal component above the threshold (image_core), each when given."""
    out = np.asarray(psf, F4)
    m = arrays.get_max(out)
    if radius is not None:
        out = circ_mask(out, m[0], m[1], radius)
    if threshold is not None:
        out, _ = arrays.image_core(out, F4(threshold), x=m[0], y=m[1])
    return out


def circ_mask(array, x0, y0, r0, inner=False, value=0):
    """CIRC_MASK: Value beyond radius r0 of (x0, y0) (within it with INNER)."""
    a = np.asarray(array)
    r = radial_dist(a.shape[1], a.shape[0], x0, y0)
    w = (r <= r0) if inner else (r > r0)
    out = a.copy()
    out[w] = value
    return out
