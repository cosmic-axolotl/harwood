"""STARFINDER: detect the stars of a field and measure their positions and fluxes with a PSF
known beforehand (starfinder.pro, Diolaiti et al. 2000, A&AS 147, 335).

Each threshold is one "basic step": the presumed stars above it (relative maxima above the
background and the stars already found) are taken by decreasing intensity, searched again
with the brighter ones subtracted, kept when they correlate with the PSF well enough, and
fitted with their neighbours; then every star found so far is fitted again. An optional
deblending follows the last threshold. Positions are IDL's: x the column, y the row, (0, 0)
the centre of the first pixel.

The routine's own steps keep their IDL names (starfinder_id, starfinder_correlate,
starfinder_fit, starfinder_check, starfinder_blend, starfinder_deblend, starfinder_analyze,
starfinder_converg).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import arrays, fitting, idl, search, shift
from . import starlist as sl
from .idl import F4
from .lists import compare_lists
from .model import image_model

#: Reproduce StarFinder 1.8.2b's deblending defect (index 0 for the new component); for
#: holding the port to the IDL code as it is, never for use.
DEBLEND_LAST_ENTRY_BUG = False


# --- parameters -----------------------------------------------------------------------

def starfinder_fwhm(psf):
    return np.array([arrays.fwhm(p, mag=3, cubic=True) for p in psf], F4)


def define_corr_box(psf_fwhm):
    box = np.asarray(idl.iround(F4(1.5) * psf_fwhm))
    return box + 1 - box % 2


def define_fit_box(psf_fwhm, wider=False):
    b = F4(2) if wider else F4(1)
    box = np.asarray(idl.iround(np.maximum(define_corr_box(psf_fwhm), F4(5) + b * psf_fwhm)))
    return box + 1 - box % 2


@dataclass
class IdPar:
    box: np.ndarray
    neigh4: bool


@dataclass
class CorrPar:
    correl_mag: int
    correlation_box: np.ndarray
    search_box: np.ndarray
    template: list
    templates: list | None
    dx: np.ndarray | None
    dy: np.ndarray | None


@dataclass
class FitPar:
    fitting_box: np.ndarray
    edge: float
    min_distance: np.ndarray
    fitting_psf: np.ndarray            # (n_psf, size, size)
    psf: np.ndarray                    # as given: 2-D, or the 3-D stack
    psf_max: np.ndarray
    psf_fwhm: np.ndarray
    fit_data: list = field(default_factory=list)


@dataclass
class DebPar:
    bin_threshold: float
    n_std: float
    box: np.ndarray
    cut: float
    tol: float
    psf_area: np.ndarray


def starfinder_corr_par(psf, psf_fwhm, correl_mag=2, interp_type="I"):
    correlation_box = define_corr_box(psf_fwhm)
    search_box = correlation_box // 2
    search_box = search_box + 1 - search_box % 2
    edge = 2 if correl_mag > 1 else 0
    temp_siz = correlation_box + 2 * edge
    template, templates = [], [] if correl_mag > 1 else None
    dx = dy = None
    for n, p in enumerate(psf):
        temp, *_ = arrays.sub_array(p, temp_siz[n])
        if correl_mag > 1:
            stack, dx, dy = shift.shifted_templates(temp, correl_mag, edge=edge,
                                                    interp_type=interp_type)
            temp, *_ = arrays.sub_array(temp, correlation_box[n])
            templates.append(stack)
        template.append(temp)
    return CorrPar(correl_mag, correlation_box, search_box, template, templates, dx, dy)


def starfinder_fit_par(psf, psf_fwhm, min_dist=1.0, wider=False):
    fitting_box = define_fit_box(psf_fwhm, wider=wider)
    stack = psf if psf.ndim == 3 else psf[None]
    psf_size = min(2 * int(fitting_box.max()), max(stack.shape[2], stack.shape[1]) - 2)
    fitting_psf = np.zeros((stack.shape[0], psf_size, psf_size), F4)
    psf_max = np.zeros(stack.shape[0], F4)
    for n, p in enumerate(stack):
        fitting_psf[n] = arrays.sub_array(p, psf_size)[0]
        psf_max[n] = p.max()
    return FitPar(fitting_box, 0.5, F4(min_dist) * psf_fwhm, fitting_psf, psf, psf_max,
                  psf_fwhm)


def starfinder_deb_par(psf, bin_threshold=0.0, cut=0.5, n_std=3, tol=0.2):
    cut = min(max(cut, 0), 1)
    tol = min(max(tol, 0), 1)
    stack = psf if psf.ndim == 3 else psf[None]
    box = np.array([idl.iround(F4(3) * arrays.peak_width(p, rel_threshold=F4(cut), mag=3))
                    for p in stack])
    area = np.array([arrays.peak_area(p, rel_threshold=F4(cut), mag=3) for p in stack], F4)
    return DebPar(bin_threshold, n_std, box, F4(cut), F4(tol), area)


# --- the state the steps share ----------------------------------------------------------

@dataclass
class _State:
    image: np.ndarray
    siz: tuple
    background: np.ndarray
    stars: np.ndarray
    noise_std: np.ndarray | None
    sv_par: dict | None
    x_bad: np.ndarray | None
    y_bad: np.ndarray | None
    id_par: IdPar
    corr_par: CorrPar
    fit_par: FitPar
    deb_par: DebPar | None
    model_data: list
    no_slant: bool
    interp_type: str
    fluxopt: bool
    svdinv: bool
    four: bool
    lst: sl.StarList | None = None


def _region(st: _State, x, y):
    if st.sv_par is None:
        return 0
    sv = st.sv_par
    return arrays.pick_region(sv["lx"], sv["ux"], sv["ly"], sv["uy"], x, y)


def _add_model(st: _State, x, y, f):
    """The stars added into (or, with -f, taken out of) the image model `stars`."""
    if st.sv_par is not None:
        sv = st.sv_par
        image_model(x, y, f, st.siz[0], st.siz[1], st.fit_par.psf, lx=sv["lx"], ux=sv["ux"],
                    ly=sv["ly"], uy=sv["uy"], model=st.stars, interp_type=st.interp_type)
    else:
        image_model(x, y, f, st.siz[0], st.siz[1], st.fit_par.psf, st.model_data,
                    model=st.stars, interp_type=st.interp_type)


def starfinder_bad(x_bad, y_bad, lx, ux, ly, uy):
    w = (x_bad >= lx) & (x_bad <= ux) & (y_bad >= ly) & (y_bad <= uy)
    if not w.any():
        return None, None
    return x_bad[w] - lx, y_bad[w] - ly


def starfinder_boxes(st: _State, x, y, boxsize, bad=False):
    i_box, lx, ux, ly, uy = arrays.sub_array(st.image, boxsize, reference=[x, y])
    s_box = st.stars[ly:uy + 1, lx:ux + 1]
    b_box = st.background[ly:uy + 1, lx:ux + 1]
    xb = yb = None
    if bad and st.x_bad is not None and st.y_bad is not None:
        xb, yb = starfinder_bad(st.x_bad, st.y_bad, lx, ux, ly, uy)
    return lx, ux, ly, uy, i_box, b_box, s_box, xb, yb


def starfinder_id(st: _State, min_intensity, x, y):
    """Is the presumed star at (x, y) still a relative maximum once the known stars and the
    background are subtracted? -> (found, x, y)."""
    r = _region(st, x, y)
    lx, ux, ly, uy, i_box, b_box, s_box, _, _ = starfinder_boxes(st, x, y, st.id_par.box[r])
    n, xs, ys, _ = search.max_search((i_box - b_box - s_box).astype(F4),
                                     min_intensity[ly:uy + 1, lx:ux + 1], x0=x - lx,
                                     y0=y - ly, nearest=True, maximum=True,
                                     four=st.id_par.neigh4)
    if n == 0:
        return False, x, y
    return True, xs[0] + lx, ys[0] + ly


def starfinder_correlate(st: _State, min_correlation, x, y):
    r = _region(st, x, y)
    cp = st.corr_par
    boxsize = cp.correlation_box[r] + cp.search_box[r] + 1
    lx, ux, ly, uy, i_box, b_box, s_box, xb, yb = starfinder_boxes(st, x, y, boxsize,
                                                                   bad=True)
    templates = cp.templates[r] if cp.correl_mag > 1 else None
    correl, xo, yo = shift.correlate_max((i_box - b_box - s_box).astype(F4), cp.template[r],
                                         x - lx, y - ly, cp.search_box[r], x_bad=xb,
                                         y_bad=yb, templates=templates, dx=cp.dx, dy=cp.dy)
    xo = xo + lx
    yo = yo + ly
    accepted = bool(correl >= min_correlation and lx <= xo <= ux and ly <= yo <= uy)
    return accepted, correl, xo, yo


def starfinder_check(fit_error, x_fit, y_fit, f_fit, lx, ux, ly, uy, lst, min_intensity,
                     fit_par: FitPar, r):
    padd = 0.0
    good = (fit_error >= 0 and x_fit.min() >= lx - padd and x_fit.max() <= ux + padd
            and y_fit.min() >= ly - padd and y_fit.max() <= uy + padd)
    if good:
        threshold = (min_intensity[idl.iround(y_fit), idl.iround(x_fit)]
                     / fit_par.psf_max[r]).astype(F4)
        good = bool((f_fit - threshold).min() >= 0)
    if good:
        md = fit_par.min_distance[r]
        s = sl.where_stars(lst, lx - md, ux + md, ly - md, uy + md)
        n, x, y, *_ = sl.star_param(lst, s)
        if n > 1:
            good = bool(arrays.reciprocal_distance(x, y).min() >= md)
    return good


def starfinder_fit(st: _State, this_max, min_intensity, re_fitting):
    """Fit the presumed star list[this_max] with the known stars in its box; keep it when the
    fit passes starfinder_check -> star_here."""
    lst = st.lst
    _, x, y, *_ = sl.star_param(lst, this_max)
    x, y = x[0], y[0]
    r = _region(st, x, y)
    fp = st.fit_par
    lx, ux, ly, uy, i_box, b_box, s_box, xb, yb = starfinder_boxes(st, x, y,
                                                                   fp.fitting_box[r], bad=True)
    w_bad = None
    if xb is not None and yb is not None:
        w_bad = arrays.coord_to_subs(xb, yb, i_box.shape[1])
    s = sl.where_stars(lst, lx + fp.edge, ux - fp.edge, ly + fp.edge, uy - fp.edge)
    n = sl.count(s)
    if re_fitting != 0:
        if n == 0 or re_fitting == 2:
            s = np.array([this_max])
            n = 1
        s_and_this = s
    else:
        s_and_this = sl.add_subscript(s, this_max)
    n, x_add, y_add, f_add, c, *_ = sl.star_param(lst, s)
    if n != 0:
        _add_model(st, x_add, y_add, -f_add)
    contrib = st.stars[ly:uy + 1, lx:ux + 1].copy()
    if st.no_slant:
        contrib = (contrib + b_box).astype(F4)
        b_box = F4(0)
    if re_fitting != 0:
        xs, ys, f0 = x_add, y_add, f_add
    else:
        _, xs, ys, f0, c, *_ = sl.star_param(lst, s_and_this)
        f0 = None
    x0 = (xs - lx).astype(F4)
    y0 = (ys - ly).astype(F4)
    noise = st.noise_std[ly:uy + 1, lx:ux + 1] if st.noise_std is not None else None
    bounds = None
    if st.sv_par is not None:                       # the regions in the box's pixels
        bounds = {k: np.asarray(v) - (lx if k in ("lx", "ux") else ly)
                  for k, v in st.sv_par.items()}
    res = fitting.fitstars(i_box, fp.fitting_psf[0] if st.sv_par is None else fp.fitting_psf,
                           x0, y0, fixed=contrib, psf_data=fp.fit_data, f0=f0,
                           background=b_box, no_slant=st.no_slant,
                           interp_type=st.interp_type, noise_std=noise, bad_data=w_bad,
                           fluxopt=st.fluxopt, svdinv=st.svdinv, sv_par=bounds)
    xf, yf, ff = res.x, res.y, res.f
    w = compare_lists(x0, y0, xf, yf).sub2c
    xf = (xf[w] + lx).astype(F4)
    yf = (yf[w] + ly).astype(F4)
    ff = ff[w]
    sx_, sy_, sf_ = res.sigma_x, res.sigma_y, res.sigma_f
    if sf_ is not None:
        sx_, sy_, sf_ = sx_[w], sy_[w], sf_[w]
    temp = lst.copy()
    sl.update_list(temp, s_and_this, xf, yf, ff, c, sx_, sy_, sf_, is_star=True)
    star_here = starfinder_check(res.fit_error, xf, yf, ff, lx, ux, ly, uy, temp,
                                 min_intensity, fp, r)
    if star_here:
        st.lst = temp
        x_add, y_add, f_add = xf, yf, ff
    elif re_fitting == 2:
        st.lst = sl.reverse_class(lst, this_max)
        n = n - 1
        if n > 0:
            keep = s_and_this[s_and_this != this_max]
            n, x_add, y_add, f_add, *_ = sl.star_param(st.lst, keep)
    if (n > 0 or re_fitting == 0) and x_add is not None:
        _add_model(st, x_add, y_add, f_add)
    return star_here


def starfinder_blend(st: _State, x, y, r):
    dp = st.deb_par
    lx, ux, ly, uy, i_box, b_box, s_box, _, _ = starfinder_boxes(st, x, y, dp.box[r])
    ima = (i_box - b_box - s_box).astype(F4)
    x0, y0 = x - lx, y - ly
    threshold = F4(ima[y0, x0] * dp.cut)
    check = True
    if st.noise_std is not None:
        check = bool(threshold > dp.n_std * st.noise_std[y, x])
    if check:
        area = arrays.peak_area(ima, x=x0, y=y0, mag=3, abs_threshold=threshold)
        check = bool(arrays.relative_error(np.atleast_1d(dp.psf_area[r]),
                                           np.atleast_1d(area))[0] > dp.tol)
    return check


def starfinder_deblend(st: _State, this_max, min_intensity, re_fitting, around=False):
    _, x, y, f, *_ = sl.star_param(st.lst, this_max)
    x, y, f = x[0], y[0], f[0]
    x0, y0 = idl.iround(x), idl.iround(y)
    r = _region(st, x, y)
    if around:
        _add_model(st, [x], [y], [-f])
    blended = starfinder_blend(st, x0, y0, r)
    if around:
        _add_model(st, [x], [y], [f])
    if not blended:
        return
    ncomp = 0
    found = star_here = True
    if around:
        ncomp += 1
    dp = st.deb_par
    while star_here:
        xx, yy = x0, y0
        if ncomp != 0:
            lx, ux, ly, uy, i_box, b_box, s_box, _, _ = starfinder_boxes(st, xx, yy, dp.box[r])
            n, xs, ys, _ = search.max_search(
                (i_box - b_box - s_box).astype(F4),
                (F4(dp.bin_threshold) * min_intensity[ly:uy + 1, lx:ux + 1]).astype(F4),
                x0=xx - lx, y0=yy - ly, maximum=True, four=st.id_par.neigh4)
            found = star_here = n != 0
            if found:
                xx, yy = xs[0] + lx, ys[0] + ly
        if found:
            if ncomp != 0:
                st.lst = sl.merge_list(st.lst, sl.create_element(xx, yy, 0))
                # The new component is the last entry. StarFinder 1.8.2b's IDL says
                # n_elements(list) - 1, which since its list became a structure of arrays
                # (September 2024) is 0: it fits the brightest star instead (see
                # DEBLEND_LAST_ENTRY_BUG).
                index = 0 if DEBLEND_LAST_ENTRY_BUG else len(st.lst) - 1
            else:
                index = this_max
            star_here = starfinder_fit(st, index, min_intensity, re_fitting)
        if star_here:
            ncomp += 1
    if ncomp == 1 and not around:
        _, x, y, f, *_ = sl.star_param(st.lst, this_max)
        _add_model(st, x, y, -f)
        st.lst = sl.reverse_class(st.lst, this_max)


def starfinder_analyze(st: _State, this_max, min_intensity, min_correlation, re_fitting):
    _, x, y, *_ = sl.star_param(st.lst, this_max)
    found, x, y = starfinder_id(st, min_intensity, x[0], y[0])
    if not found:
        return
    accepted, c, x, y = starfinder_correlate(st, min_correlation, x, y)
    if not accepted:
        return
    sl.update_list(st.lst, this_max, x, y, 0, c)
    starfinder_fit(st, this_max, min_intensity, re_fitting)


def starfinder_converg(list0, lst, a_tol=1e-2, ph_tol=1e-2):
    s = sl.where_stars(lst)
    if sl.count(s) == 0:
        return True
    _, x0, y0, f0, *_ = sl.star_param(list0, s)
    _, x, y, f, *_ = sl.star_param(lst, s)
    return (arrays.convergence(x0, x, a_tol, absolute=True)
            and arrays.convergence(y0, y, a_tol, absolute=True)
            and arrays.convergence(f0, f, ph_tol))


# --- the main routine -------------------------------------------------------------------

@dataclass
class Result:
    x: np.ndarray
    y: np.ndarray
    f: np.ndarray
    sigma_x: np.ndarray
    sigma_y: np.ndarray
    sigma_f: np.ndarray
    c: np.ndarray
    background: np.ndarray
    stars: np.ndarray
    n_presumed: int
    messages: list


@np.errstate(over="ignore", invalid="ignore")      # as IDL: a fit that diverges is dropped
def starfinder(image, psf, threshold, min_correlation, *, sv_par=None, x_bad=None,
               y_bad=None, background=None, back_box=None, rel_threshold=False,
               noise_std=None, deblend=False, deblost=False, n_iter=1,
               no_intermediate_iter=False, x_input=None, y_input=None, f_input=None,
               c_input=None, correl_mag=2, interp_type="I", min_distance=1.0,
               no_slant=False, four=False, pre_smooth=False, minif=None, sky_median=False,
               sky_medbox=None, cubic=None, bin_threshold=0.0, cut_threshold=0.5,
               bin_n_stdev=3, bin_tolerance=0.2, fluxopt=False, svdinv=False,
               astrometric_tol=1e-2, photometric_tol=1e-2) -> Result:
    """StarFinder on Image with Psf (2-D, or a 3-D stack (n, ny, nx) with sv_par's bounds
    {lx, ux, ly, uy}). Threshold is a list of levels, one basic step each; relative to
    NOISE_STD with rel_threshold. The keywords are IDL's, in lower case."""
    image = np.asarray(image, F4)
    psf = np.asarray(psf, F4)
    if (psf.ndim == 3) != (sv_par is not None):
        raise ValueError("a stack of PSFs goes with the bounds of its regions (sv_par)")
    sy, sx = image.shape
    siz = (sx, sy)
    msgs: list[str] = []

    def bkg(img):
        return search.estimate_background(img, back_box, sky_median=sky_median,
                                          sky_medbox=sky_medbox, cubic=cubic)

    if background is None:
        background = np.zeros((sy, sx), F4) if back_box is None else bkg(image)
    background = np.asarray(background, F4)
    if noise_std is not None:
        noise_std = np.asarray(noise_std, F4)
        if noise_std.size != image.size:
            noise_std = np.full((sy, sx), noise_std.ravel()[0], F4)
    stars = np.zeros((sy, sx), F4)
    re_fitting = 0
    if x_input is not None and y_input is not None and f_input is not None:
        re_fitting = 2
    stack = psf if psf.ndim == 3 else psf[None]
    psf_fwhm = starfinder_fwhm(stack)
    id_par = IdPar(define_fit_box(psf_fwhm), bool(four))
    corr_par = starfinder_corr_par(stack, psf_fwhm, correl_mag=correl_mag,
                                   interp_type=interp_type)
    fit_par = starfinder_fit_par(psf, psf_fwhm, min_dist=min_distance, wider=re_fitting == 2)
    deb_par = (starfinder_deb_par(psf, bin_threshold, cut_threshold, bin_n_stdev,
                                  bin_tolerance) if deblend or deblost else None)
    st = _State(image, siz, background, stars, noise_std, sv_par,
                None if x_bad is None else np.asarray(x_bad),
                None if y_bad is None else np.asarray(y_bad),
                id_par, corr_par, fit_par, deb_par, [], no_slant, interp_type, fluxopt,
                svdinv, four)
    thresholds = np.atleast_1d(np.asarray(threshold, F4))
    n_levels = thresholds.size
    n_stars = n_presumed = n_max = 0
    if re_fitting == 2:
        n_levels = 1
        n_stars = np.size(f_input)
        st.lst = sl.sort_list(sl.reverse_class(sl.starlist(n_stars, x_input, y_input,
                                                           f_input, c_input)))
        _add_model(st, np.asarray(x_input, F4), np.asarray(y_input, F4),
                   np.asarray(f_input, F4))
    for n_lev in range(n_levels):
        threshold_n = thresholds[n_lev]
        if rel_threshold and noise_std is not None:
            threshold_n = (threshold_n * noise_std).astype(F4)
        if np.ndim(threshold_n) == 0:
            threshold_n = np.full((sy, sx), threshold_n, F4)
        if re_fitting == 0:
            msgs.append("search for candidate stars")
            n_max, x0, y0, i0 = search.search_objects((image - st.stars).astype(F4),
                                                      threshold_n, background=st.background,
                                                      pre_smooth=pre_smooth, minif=minif,
                                                      four=four)
            n_presumed += n_max
        if n_max != 0 and re_fitting == 0:
            msgs.append("analysis of candidate stars")
            list_of_max = sl.starlist(n_max, x0, y0, i0)
            st.lst = sl.merge_list(st.lst, sl.sort_list(list_of_max))
            for n in range(n_stars, n_stars + n_max):
                starfinder_analyze(st, n, threshold_n, min_correlation, re_fitting)
            st.lst, n_stars = sl.extract_stars(st.lst)
            st.lst = sl.sort_list(st.lst)
            if back_box is not None:
                st.background = bkg((image - st.stars).astype(F4))
            st.fit_par = starfinder_fit_par(psf, psf_fwhm, min_dist=min_distance, wider=True)
        if deblend and n_lev == n_levels - 1 and n_stars != 0 and re_fitting == 0:
            msgs.append("deblending of detected stars")
            for n in range(n_stars):
                starfinder_deblend(st, n, threshold_n, re_fitting, around=True)
            st.lst, n_stars = sl.extract_stars(st.lst)
            st.lst = sl.sort_list(st.lst)
            if back_box is not None:
                st.background = bkg((image - st.stars).astype(F4))
        if deblost and n_lev == n_levels - 1 and re_fitting == 0:
            msgs.append("search for blends among lost objects")
            n_max, x0, y0, i0 = search.search_objects((image - st.stars).astype(F4),
                                                      threshold_n, background=st.background,
                                                      pre_smooth=pre_smooth, minif=minif,
                                                      four=four)
            if n_max != 0:
                list_of_max = sl.starlist(n_max, x0, y0, i0)
                st.lst = sl.merge_list(st.lst, sl.sort_list(list_of_max))
                for n in range(n_stars, n_stars + n_max):
                    starfinder_deblend(st, n, threshold_n, re_fitting)
                st.lst, n_stars = sl.extract_stars(st.lst)
                st.lst = sl.sort_list(st.lst)
                if back_box is not None:
                    st.background = bkg((image - st.stars).astype(F4))
        maxit = n_iter if n_lev == n_levels - 1 else (0 if no_intermediate_iter else 1)
        list0 = st.lst.copy() if n_stars != 0 else None
        if re_fitting == 0:
            re_fitting = 1
        it = 0
        converging = n_stars == 0
        while it < maxit and not converging:
            msgs.append("re-fitting" if n_lev < n_levels - 1
                        else f"re-fitting: iteration {it + 1}")
            for n in range(n_stars):
                if sl.is_star(st.lst, n) or re_fitting == 1:
                    starfinder_fit(st, n, threshold_n, re_fitting)
            if maxit > 1:
                converging = starfinder_converg(list0, st.lst, astrometric_tol,
                                                photometric_tol)
            it += 1
            list0 = st.lst.copy()
        if re_fitting == 1:
            re_fitting = 0
        st.fit_par = starfinder_fit_par(psf, psf_fwhm, min_dist=min_distance)
    empty = np.zeros(0, F4)
    x = y = f = sx_ = sy_ = sf_ = c = empty
    if n_stars != 0:
        st.lst, n_stars = sl.extract_stars(st.lst)
        st.lst = sl.sort_list(st.lst)
        lst = st.lst
        x, y, f, c = lst.x, lst.y, lst.f, lst.c
        sx_, sy_, sf_ = lst.sigma_x, lst.sigma_y, lst.sigma_f
    if re_fitting != 2:
        msgs.append(f"{n_presumed} candidate stars")
    msgs.append(f"{n_stars} detected stars")
    return Result(x, y, f, sx_, sy_, sf_, c, st.background, st.stars, n_presumed, msgs)
