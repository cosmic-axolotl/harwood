"""IMAGE_MODEL: a sum of shifted, scaled replicas of the PSF (image_model.pro).

The fixed PSF (a 2-D array) and the stack of local PSFs on a grid (3-D, with the grid's bounds)
are ported; the parametric models IDL names by a string (Moffat, Airy, resampled) are not.
"""

from __future__ import annotations

import numpy as np

from . import arrays, idl, shift
from .idl import F4


def image_model(x, y, f, x_size, y_size, psf, data: list | None = None, ref_pix=None,
                lx=None, ux=None, ly=None, uy=None, model=None, interp_type="I"):
    """Each star (x[n], y[n]) with flux f[n] added into Model (a new zero image of x_size x
    y_size when None) as the PSF moved by the fraction of a pixel and placed with its
    reference pixel (its maximum) on the star's nearest pixel. With a 3-D stack and the
    bounds lx, ux, ly, uy, each star takes the PSF of the region it falls in.

    `data` keeps IMAGE_SHIFT's interpolation data between calls on a fixed PSF, as IDL's
    Data pointer does. Model is changed in place and returned."""
    image = np.zeros((int(y_size), int(x_size)), F4) if model is None else model
    x = np.atleast_1d(x)
    y = np.atleast_1d(y)
    f = np.atleast_1d(f)
    if f.dtype.kind != "f":
        f = f.astype(F4)            # IDL: an integer times a float is a float
    psf = np.asarray(psf)
    fixed = psf.ndim == 2
    space_var = psf.ndim == 3 and lx is not None
    if not (fixed or space_var):
        raise NotImplementedError("parametric PSF models are not ported")
    first = psf if fixed else psf[0]
    if ref_pix is None:
        ref_pix = arrays.get_max(first)
    aux = data if data is not None else []
    for n in range(f.size):
        ix, iy = idl.iround(x[n]), idl.iround(y[n])
        dx = x[n] - ix
        dy = y[n] - iy
        if fixed:
            psf_xy = shift.image_shift(psf, dx, dy, interp_type, aux)
        else:
            r = arrays.pick_region(lx, ux, ly, uy, x[n], y[n])
            psf_xy = shift.image_shift(psf[r], dx, dy, interp_type)
        arrays.add_overlap(image, f[n] * psf_xy, [ix, iy], ref_pix)
    return image
