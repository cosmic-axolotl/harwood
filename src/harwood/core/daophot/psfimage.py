"""The PSF image: dp_readpsf (daolib/dpreadpsf.x) and seepsf's dp_mkimage.

A daophot PSF is an image whose header holds the analytic function (FUNCTION, NPARS,
PAR1..), its centre and height on the frame it came from (PSFX, PSFY, PSFHEIGHT,
PSFMAG), the radius it was made with, and whose pixels are the look-up tables: one
plane for VARORDER 0, three for 1, six for 2 (none for -1), each on a grid twice as
fine as the image's.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..jit import jit
from .profile import FUNCTIONS, dp_usepsf

f32 = np.float32

_NVLTABLE = {-1: 0, 0: 1, 1: 3, 2: 6}


@dataclass
class PSF:
    """A daophot PSF as dp_readpsf leaves it in the PSFFIT structure."""

    function: int                      # FCTN_* code
    psfx: np.float32
    psfy: np.float32
    height: np.float32
    psfmag: np.float32
    pars: np.ndarray                   # float32, NPARS long
    psfrad: np.float32                 # the radius it was made with, pixels
    varorder: int
    fexpand: bool
    lut: np.ndarray                    # float32 [nterm, npsf, npsf] (empty if none)
    header: dict = field(default_factory=dict)

    @property
    def nvltable(self) -> int:
        return _NVLTABLE[self.varorder]

    @property
    def nfextable(self) -> int:
        return 5 if self.fexpand else 0

    @property
    def size(self) -> int:
        return 0 if self.nvltable + self.nfextable <= 0 else int(self.lut.shape[-1])

    def relbright(self, magnitude) -> np.float32:
        """DAO_RELBRIGHT: a star's brightness relative to the PSF's."""
        return f32(math.pow(10.0, float(f32(f32(0.4) * f32(self.psfmag - f32(magnitude))))))

    def magcheck(self, magnitude) -> np.float32:
        """DAO_MAGCHECK, the exponent DAO_RELBRIGHT raises 10 to."""
        return f32(f32(0.4) * f32(self.psfmag - f32(magnitude)))

    def evaluate(self, dx, dy, bright, deltax, deltay):
        """dp_usepsf on this PSF: (value, dv/dxc, dv/dyc)."""
        return dp_usepsf(self.function, f32(dx), f32(dy), f32(bright), self.pars,
                         self.lut, self.size, self.nvltable, self.nfextable,
                         f32(deltax), f32(deltay))


def read_psf(path, rpsfrad=None, scale=1.0) -> PSF:
    """dp_readpsf: the PSF image at `path`. With `rpsfrad` (the radius asked for, in
    scale units) the radius used is the smaller of it and the one stored, as IRAF has
    it; without, the one stored."""
    from astropy.io import fits

    with fits.open(path, memmap=False) as hdul:
        hdu = hdul[0]
        h = hdu.header
        name = str(h["FUNCTION"]).strip()
        if name not in FUNCTIONS[:6]:
            raise ValueError(f"Unknown PSF function in PSF image: {name!r}")
        npars = int(h["NPARS"])
        pars = np.array([h[f"PAR{i}"] for i in range(1, npars + 1)], dtype=f32)
        stored = f32(h["PSFRAD"])
        if "SCALE" in h:
            stored = f32(stored / f32(h["SCALE"]))
        psfrad = stored if rpsfrad is None else min(f32(f32(rpsfrad) / f32(scale)), stored)
        varorder = int(h["VARORDER"])
        fexpand = bool(h["FEXPAND"])
        nterm = _NVLTABLE[varorder] + (5 if fexpand else 0)
        if nterm > 0:
            lut = np.asarray(hdu.data, dtype=f32)
            if lut.ndim == 2:
                lut = lut[np.newaxis]
            lut = np.ascontiguousarray(lut[:nterm])
        else:
            lut = np.zeros((1, 1, 1), dtype=f32)
        return PSF(FUNCTIONS.index(name) + 1, f32(h["PSFX"]), f32(h["PSFY"]),
                   f32(h["PSFHEIGH"] if "PSFHEIGH" in h else h["PSFHEIGHT"]),
                   f32(h["PSFMAG"]), pars, psfrad, varorder, fexpand, lut, _cards(h))


def _cards(header) -> dict:
    """The header's cards that parse; IRAF writes some (DATAMIN = INDEF) that do not."""
    out = {}
    for card in header.cards:
        try:
            out[card.keyword] = card.value
        except Exception:  # noqa: BLE001 - an unparsable card is left out
            continue
    return out


@jit
def _mkimage(function, pars, lut, npsf, nvl, nfe, height, scale, start, delta, im_size,
             psfradsq, dxfrom, dyfrom):
    out = np.zeros((im_size, im_size), dtype=np.float32)
    for j in range(im_size):
        dy = f32(start + f32(delta * f32(j)))
        dysq = f32(dy * dy)
        for i in range(im_size):
            dx = f32(start + f32(delta * f32(i)))
            drsq = f32(f32(dx * dx) + dysq)
            if drsq >= psfradsq:
                out[j, i] = f32(0.0)
            else:
                v, _, _ = dp_usepsf(function, dx, dy, height, pars, lut, npsf, nvl, nfe,
                                    dxfrom, dyfrom)
                out[j, i] = f32(scale * v)
    return out


def seepsf_image(psf: PSF, dimension=None, xpsf=None, ypsf=None, magnitude=None):
    """dp_mkimage: the PSF sampled on an image, as seepsf writes it. Returns the
    pixels and the title IRAF gives them."""
    if psf.size > 0:
        psfrad = f32(f32(f32(f32(psf.size - 1) / f32(2.0)) - f32(1.0)) / f32(2.0))
    else:
        psfrad = psf.psfrad
    psfradsq = f32(psfrad * psfrad)
    psf_size = 2 * int(psfrad) + 1
    if dimension is not None and dimension % 2 == 0:
        dimension += 1
    im_size = psf_size if dimension is None else int(dimension)
    if xpsf is None:
        dx = psf.psfx
        dxfrom = f32(f32(f32(psf.psfx - f32(1.0)) / psf.psfx) - f32(1.0))
    else:
        dx = f32(xpsf)
        dxfrom = f32(f32(f32(f32(xpsf) - f32(1.0)) / psf.psfx) - f32(1.0))
    if ypsf is None:
        dy = psf.psfy
        dyfrom = f32(f32(f32(psf.psfy - f32(1.0)) / psf.psfy) - f32(1.0))
    else:
        dy = f32(ypsf)
        dyfrom = f32(f32(f32(f32(ypsf) - f32(1.0)) / psf.psfy) - f32(1.0))
    scale = f32(1.0) if magnitude is None else psf.relbright(magnitude)
    title = "PSF evaluated at X: %.2f Y: %.2f Mag: %.3f" % (  # noqa: UP031
        dx, dy, psf.psfmag if magnitude is None else f32(magnitude))
    start = f32(-(psf_size - 1) / 2.0)
    delta = f32(f32(psf_size - 1) / f32(im_size - 1))
    pixels = _mkimage(psf.function, psf.pars, psf.lut, psf.size, psf.nvltable,
                      psf.nfextable, psf.height, scale, start, delta, im_size, psfradsq,
                      dxfrom, dyfrom)
    return pixels, title


def write_image(path, pixels, title, overwrite=False):
    from astropy.io import fits

    hdu = fits.PrimaryHDU(np.asarray(pixels, dtype=f32))
    hdu.header["OBJECT"] = title
    hdu.writeto(Path(path), overwrite=overwrite)
