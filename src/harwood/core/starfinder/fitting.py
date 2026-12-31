"""Fitting a group of stars: StarFinder's fitstars (with fs_model, fs_iacobi and the rest of
fitstars.pro), newton_gauss, ls_sys, ginv, min_norm_inversion and fitting_errors.

The model is the stars (shifted replicas of the PSF) plus a fixed image (the stars outside the
box) plus a slanting plane, unless the background is given and kept; Newton-Gauss iterations
until the positions move less than POS_TOL pixels and the fluxes less than PHOT_TOL.

Matrix products are worked in double and kept as float32, IDL's type for them: GDL's own
float products add in an order of their own, and the last bit can differ. The Jacobian's
derivatives come from FFTs, which numpy works in double where GDL's FFTW works in single.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import arrays, idl, model
from .idl import F4


def _f4(a):
    return np.asarray(a, dtype=np.float64).astype(F4)


def ls_sys(a, b, weights=None, mask=None):
    """LS_SYS: the normal equations of the system a p = b, a being (n_pix, npar) (IDL's
    [npar, n_pix]), each row weighted and the masked ones left out -> (hessian, gradient),
    float32."""
    a = np.asarray(a)
    n_rows = a.shape[0]
    aw = a
    if weights is not None and np.size(weights) == n_rows:
        aw = (aw * np.asarray(weights).reshape(-1)[:, None]).astype(F4)
    if mask is not None and np.size(mask):
        pix = np.atleast_1d(mask)
        if pix.min() >= 0 and pix.max() < n_rows:
            m = np.ones(n_rows, F4)
            m[pix] = 0
            aw = (aw * m[:, None]).astype(F4)
    grad = _f4(aw.astype(np.float64).T @ np.asarray(b, np.float64))
    hess = _f4(a.astype(np.float64).T @ aw.astype(np.float64))
    return hess, grad


def ginv(a):
    """GINV: the Moore-Penrose generalized inverse by Gram-Schmidt orthogonalization
    (gs_orth), worked in double -> (inverse, rank); float32 back for float32 input."""
    a = np.asarray(a)
    n = a.shape[0]
    v = a.astype(np.float64).T.copy()        # v[k] is IDL's v[*,k]: column k of a
    u = np.eye(n)
    li = np.zeros(n, np.int64)
    tol = 2 * np.finfo(np.float64).eps
    for this in range(n):
        if this > 0:
            norm = float(np.dot(v[this], v[this]))
            prod = v[:this] @ v[this]
            v[this] = v[this] - (prod * li[:this]) @ v[:this]
            u[this] = u[this] - prod @ u[:this]
            new_norm = float(np.dot(v[this], v[this]))
            indep = norm != 0 and new_norm / norm > tol
            if indep:
                li[this] = 1
                norm = 1 / np.sqrt(new_norm)
            else:
                prod = u[:this] @ u[this]
                v[this] = -((prod * li[:this]) @ v[:this])
                li[this] = 0
                norm = 1 / np.sqrt(np.dot(u[this], u[this]))
        else:
            norm = np.sqrt(np.dot(v[0], v[0]))
            if norm != 0:
                norm = 1 / norm
                li[0] = 1
            else:
                li[0] = 0
        v[this] = v[this] * norm
        u[this] = u[this] * norm
    inv = u.T @ v                              # IDL's a_inv # transpose(u), numpy's way
    if a.dtype != np.float64:
        inv = inv.astype(F4)
    return inv, int(li.sum())


def svd_inv_matrix(a):
    """SVD_INV_MATRIX: (a^T a)^+ a^T by singular value decomposition, the singular values
    below max * eps dropped (float32's eps for float32 input)."""
    a = np.asarray(a, np.float64)
    eps = np.finfo(F4).eps
    ata = a.T @ a
    uu, sv, vt = np.linalg.svd(ata)
    keep = np.abs(sv) >= np.abs(sv).max() * eps
    sv_inv = np.where(keep, 1 / np.where(keep, sv, 1), 0)
    b = (vt.T * sv_inv) @ uu.T
    return _f4(b @ a.T)


def min_norm_inversion(a, b, svdinv=False):
    """MIN_NORM_INVERSION -> (x, inverse): x = b # inverse(a)."""
    a = np.asarray(a)
    if a.size == 1:
        inv = F4(1) / a.reshape(())
        return (b * inv).astype(F4), inv
    inv = svd_inv_matrix(a) if svdinv else ginv(a)[0]
    x = _f4(inv.astype(np.float64) @ np.asarray(b, np.float64))
    return x, inv


def fitting_errors(inverse):
    """FITTING_ERRORS: the square roots of the inverse's diagonal (negative ones as 0)."""
    d = np.diag(np.asarray(inverse))
    return np.sqrt(np.maximum(d, 0)).astype(d.dtype)


def newton_gauss(model_fun, iacobi_fun, converg_fun, ini_x, data, pvar=None, bad_data=None,
                 maxit=30, inverse_var=None, svdinv=False):
    """NEWTON_GAUSS -> (converged, x, sigma_x, model, it)."""
    w_bad = bad_data
    n_data = np.size(data)
    if inverse_var is not None and np.size(inverse_var) == 1:
        inverse_var = np.full(n_data, np.ravel(inverse_var)[0])
    it = 0
    x = np.asarray(ini_x, dtype=F4).copy()
    npar = x.size
    pv = np.ones(npar, np.int64) if pvar is None else np.asarray(pvar)
    model_ = model_fun(x)
    converging = False
    inv_hessian = None
    data = np.asarray(data)
    while it < maxit and not converging:
        it += 1
        jac = iacobi_fun(x, pvar is not None)
        hess, grad = ls_sys(jac, (data - model_).reshape(-1), weights=inverse_var, mask=w_bad)
        dx, inv_hessian = min_norm_inversion(hess, grad, svdinv=svdinv)
        dxv = np.zeros(npar, F4)
        dxv[pv == 1] = dx
        x0 = x
        x = (x + dxv).astype(F4)
        model_ = model_fun(x)
        converging = converg_fun(x0, x)
    sigma_x = None
    if converging and inverse_var is not None:
        sigma_x = np.zeros(npar, F4)
        sigma_x[pv == 1] = fitting_errors(inv_hessian)
    return converging, x, sigma_x, model_, it


def fs_param(x, y, f, b, nstar, b_nterms):
    p = np.zeros(3 * nstar + b_nterms, F4)
    p[:nstar] = f
    subs = nstar + 2 * np.arange(nstar)
    p[subs] = x
    p[subs + 1] = y
    if b_nterms:
        p[3 * nstar:3 * nstar + np.size(b)] = b
    return p


def fs_deparam(p, nstar, b_nterms):
    f = p[:nstar]
    subs = nstar + 2 * np.arange(nstar)
    x = p[subs]
    y = p[subs + 1]
    b = p[3 * nstar:3 * nstar + b_nterms] if b_nterms else None
    return x, y, f, b


def fs_center_derivatives(stack, x_frequency, y_frequency):
    """The derivatives of shifted images with respect to their shift, by Fourier: 2 pi / size
    times the transform times the frequency, times -i, transformed back -> (stars, 2, ny,
    nx), along x and along y. One transform forward serves both."""
    from .shift import _fft

    sy, sx = stack.shape[-2:]
    ft = _fft(stack)[:, None]
    scale = F4(2) * F4(np.pi)
    d = np.concatenate([(scale / F4(sx)) * ft * x_frequency,
                        (scale / F4(sy)) * ft * y_frequency], axis=1)
    d = (d.imag - 1j * d.real).astype(np.complex64)
    return _fft(d, inverse=True).real.astype(F4)


@dataclass
class _FitData:
    image: np.ndarray
    fixed_image: object
    psf: np.ndarray
    psf_stack: np.ndarray
    x_frequency: np.ndarray
    y_frequency: np.ndarray
    sx: int
    sy: int
    nstar: int
    b_nterms: int
    pos_tol: float
    phot_tol: float
    interp_type: str
    psf_data: list = field(default_factory=list)
    bounds: dict = field(default_factory=dict)


def _fs_model(p, d: _FitData):
    x, y, f, b = fs_deparam(p, d.nstar, d.b_nterms)
    out = np.zeros((d.sy, d.sx), F4)
    for n in range(d.nstar):
        d.psf_stack[n] = model.image_model(x[n], y[n], np.array([1], F4), d.sx, d.sy, d.psf,
                                           d.psf_data, interp_type=d.interp_type,
                                           **d.bounds)
        out = (out + f[n] * d.psf_stack[n]).astype(F4)
    out = (out + d.fixed_image).astype(F4)
    if d.b_nterms:
        out = (out + arrays.plane(b[0], b[1], b[2], d.sx, d.sy)).astype(F4)
    return out


def _fs_iacobi(p, d: _FitData, fluxopt):
    nstar, sx, sy = d.nstar, d.sx, d.sy
    npar = (nstar if fluxopt else 3 * nstar) + d.b_nterms
    n_pix = sx * sy
    jac = np.zeros((npar, n_pix), F4)
    jac[:nstar] = d.psf_stack.reshape(nstar, n_pix)
    if not fluxopt:
        der = fs_center_derivatives(d.psf_stack, d.x_frequency, d.y_frequency)
        jac[nstar:3 * nstar] = (np.asarray(p[:nstar])[:, None, None, None] * der).reshape(
            2 * nstar, n_pix)
    k = nstar if fluxopt else 3 * nstar
    if d.b_nterms:
        jac[k] = 1
    if d.b_nterms == 3:
        jac[k + 1] = arrays.plane(F4(0), F4(1), F4(0), sx, sy).reshape(-1)
        jac[k + 2] = arrays.plane(F4(0), F4(0), F4(1), sx, sy).reshape(-1)
    return jac.T


def _fs_convergence(p0, p, d: _FitData):
    x0, y0, f0, _ = fs_deparam(p0, d.nstar, d.b_nterms)
    x, y, f, _ = fs_deparam(p, d.nstar, d.b_nterms)
    return (arrays.convergence(x0, x, d.pos_tol, absolute=True)
            and arrays.convergence(y0, y, d.pos_tol, absolute=True)
            and arrays.convergence(f0, f, d.phot_tol))


def fs_weights(var):
    var = np.asarray(var)
    min_var = var.min()
    if min_var <= 0:
        min_var = var.max() * F4(1e-15)
    return (F4(1) / np.maximum(var, min_var)).astype(var.dtype)


def fs_error(model_, data, weights=None, w_bad=None):
    w = 1 if weights is None else weights
    d = (w * (model_ - data) ** 2).astype(F4)
    if w_bad is not None and np.size(w_bad) and np.min(w_bad) >= 0:
        np.put(d, np.atleast_1d(w_bad), 0)
    return idl.total(d)


@dataclass
class FitResult:
    x: np.ndarray
    y: np.ndarray
    f: np.ndarray
    b: np.ndarray | None
    fit_error: float
    sigma_x: np.ndarray | None = None
    sigma_y: np.ndarray | None = None
    sigma_f: np.ndarray | None = None
    sigma_b: np.ndarray | None = None
    model: np.ndarray | None = None
    it: int = 0


def fitstars(image, psf, x0, y0, fixed=None, psf_data: list | None = None, f0=None,
             background=None, no_slant=False, pos_tol=0.01, phot_tol=0.01,
             interp_type="I", noise_std=None, bad_data=None, fluxopt=False,
             svdinv=False, sv_par: dict | None = None) -> FitResult:
    """FITSTARS: fit the stars near (x0, y0) in Image with the PSF, the FIXED image and a
    slanting plane (or the BACKGROUND kept, with NO_SLANT) -> FitResult; fit_error -1 when
    the iterations do not converge. With a stack of PSFs, SV_PAR is the bounds of their
    regions (lx, ux, ly, uy) in the box's own pixels."""
    image = np.asarray(image)
    sy, sx = image.shape
    fixed_image = F4(0) if fixed is None else fixed
    if background is None and f0 is None:
        background = F4(0)
    if not no_slant:
        b_nterms = 3
        b = np.zeros(3, F4)
        if background is not None:
            bg = np.asarray(background, F4)
            b[0] = idl.total(bg) / F4(bg.size)
    else:
        b_nterms = 0
        b = F4(0)
    x0 = np.atleast_1d(np.asarray(x0, F4))
    y0 = np.atleast_1d(np.asarray(y0, F4))
    nstar = x0.size
    d = _FitData(image=image, fixed_image=fixed_image, psf=psf,
                 psf_stack=np.zeros((nstar, sy, sx), F4),
                 x_frequency=idl.outer(arrays.frequency(sx), np.ones(sy, F4)),
                 y_frequency=idl.outer(np.ones(sx, F4), arrays.frequency(sy)),
                 sx=sx, sy=sy, nstar=nstar, b_nterms=b_nterms, pos_tol=pos_tol,
                 phot_tol=phot_tol, interp_type=interp_type,
                 psf_data=psf_data if psf_data is not None else [], bounds=sv_par or {})
    one = psf
    if psf.ndim == 3:                               # the mean PSF of the stack
        one = np.zeros(psf.shape[1:], F4)
        for p in psf:
            one = (one + p).astype(F4)
        one = (one / F4(psf.shape[0])).astype(F4)
    box, *_ = arrays.sub_array(one, sx, sy)
    max_psf = box.max()
    x, y = x0, y0
    if f0 is None:
        sub = (image - fixed_image - background).astype(F4)
        f = sub[np.clip(idl.iround(y), 0, sy - 1), np.clip(idl.iround(x), 0, sx - 1)]
        f = (f / max_psf).astype(F4)
    else:
        f = np.atleast_1d(np.asarray(f0, F4))
    p0 = fs_param(x, y, f, b, nstar, b_nterms)
    pvar = None
    if fluxopt:
        pvar = np.ones(p0.size, np.int64)
        k = nstar + 2 * np.arange(nstar)
        pvar[k] = 0
        pvar[k + 1] = 0
    weights = fs_weights(np.asarray(noise_std, F4) ** 2) if noise_std is not None else None
    try:
        converged, p, sigma_p, model_, it = newton_gauss(
            lambda q: _fs_model(q, d), lambda q, fo: _fs_iacobi(q, d, fo),
            lambda q0, q: _fs_convergence(q0, q, d), p0, image, pvar=pvar,
            bad_data=bad_data, inverse_var=weights, svdinv=svdinv)
    except (ArithmeticError, np.linalg.LinAlgError):
        return FitResult(x0, y0, f, None, -1)        # IDL's CATCH: fit_error = -1
    if not converged:
        return FitResult(x0, y0, f, None, -1, it=it)
    err = fs_error(model_, image, weights, bad_data)
    x, y, f, b = fs_deparam(p, nstar, b_nterms)
    out = FitResult(x.copy(), y.copy(), f.copy(), b, float(err), model=model_, it=it)
    if sigma_p is not None:
        out.sigma_x, out.sigma_y, out.sigma_f, out.sigma_b = fs_deparam(sigma_p, nstar,
                                                                        b_nterms)
        if fluxopt:
            out.sigma_x = np.zeros(nstar, F4)
            out.sigma_y = np.zeros(nstar, F4)
    return out
