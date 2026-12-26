"""IRAF's images.imgeom.im3dtran, pkg/images/imgeom/src/t_im3dtran.x: the axes of a cube
in another order, and its world system with them; and the same for imtranspose (imtrans.gx).

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import numpy as np

from . import imwcs
from .imwcs import _mmul, _vmul
from .wcsctran import translated
from .wcsedit import mw_open, newsystem, ssystem


def transpose(data: np.ndarray, order: tuple[int, int, int]) -> np.ndarray:
    """The cube (axis 1 last, as numpy has it) whose axis k is the old axis order[k]."""
    return np.ascontiguousarray(np.transpose(
        data, [3 - order[2], 3 - order[1], 3 - order[0]]))


def wcs(source, header, order: tuple[int, ...]) -> None:
    """im3dtrmw and mw_saveim: the world system of `source`, its axes in the new order,
    into `header`. For two axes, (2, 1), it is imtranspose's imtrmw.

    IRAF writes the inverse permutation as the Lterm (LTMi_j) when the three axes go round
    -- 231 and 312, the only two that are not their own inverse -- so its physical
    coordinates come out on the wrong axes; here they are the input's, as in the others."""
    if "NAXIS" not in source:           # a header without its structural cards, as mef's
        source = source.copy()
        source.insert(0, ("NAXIS", len(order)))
    mw = imwcs.loadim(source)
    pdim = mw.ndim
    old = [k - 1 for k in order] + list(range(len(order), pdim))
    wp = mw.wcs
    r = wp.r if wp.r is not None else np.zeros(pdim)
    w = wp.w if wp.w is not None else np.zeros(pdim)
    cd = wp.cd if wp.cd is not None else np.eye(pdim)
    # the Wterm of the logical pixels, its axes moved
    nr = (_vmul(mw.ltm, r) + mw.ltv)[old]
    ncd = _mmul(cd, imwcs.invertd(mw.ltm))[np.ix_(old, old)]
    # the Lterm, through mw_translated: ltm[i][j] is Fortran's ltm(i, j)
    turn = [[1.0 if old[j] == i else 0.0 for j in range(pdim)] for i in range(pdim)]
    translated(mw, [0.0] * pdim, turn, [0.0] * pdim, pdim)

    new = mw_open(pdim)
    name = wp.gwattrs(0, "system") or wp.name
    if len(mw.systems) > 2:
        newsystem(new, name, pdim)
    else:                                   # no world system: the physical one
        ssystem(new, name)
    new.ltm, new.ltv = mw.ltm, mw.ltv
    new.axmap = mw.axmap
    np_ = new.wcs
    np_.r = _vmul(imwcs.invertd(mw.ltm), nr - mw.ltv)
    np_.w, np_.cd = w[old], _mmul(ncd, mw.ltm)
    for axis, source_axis in enumerate(old, 1):
        np_.swtype([axis], wp.gwattrs(source_axis + 1, "wtype") or "linear")
    for axis, source_axis in enumerate(old, 1):
        for number, name, value in list(wp.attrs):
            if number == source_axis + 1:
                np_.swattrs(axis, name, value)
    imwcs.saveim(new, header)
