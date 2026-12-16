"""IRAF's wcsreset and wcsedit (images.imcoords), on core.imwcs.

The image's WCS as MWCS holds it -- the systems physical, logical and the
image's own world system, each with its wterm (r, w, cd) and attributes --
edited in the logical frame IRAF shows it in: CRPIX = LTM r + LTV and
CD = cd LTM^-1, put back as r = LTM^-1 (CRPIX - LTV) and cd = CD LTM after
the edit, and written with mw_saveim.

Matrices are in core.imwcs's row form; IRAF's Fortran ltm[i,j] and cd[i,j]
are row[j-1, i-1], so the same flat index, which is how a cursor-mode edit
of an axis beyond the image lands on another element of the matrix, as in
IRAF.
"""

from __future__ import annotations

import re

import numpy as np

from . import imwcs, iraffmt
from .imwcs import Mwcs, System, _mmul, _vmul

IM_MAXDIM = 7
MAX_NRANGES = 10
WCSPARS = ("CRVAL", "CRPIX", "CD", "LTV", "LTM", "WTYPE", "AXTYPE", "UNITS", "LABEL",
           "FORMAT")
WCSCMDS = ("?", "show", "update", "quit")


def strdic(word: str, dictionary) -> tuple[int, str]:
    """strdic: (entry, the word as the dictionary has it). An ambiguous
    abbreviation is 0, but the word comes back as the last entry it matched,
    as IRAF overwrites it."""
    s = word.lstrip(" \t")
    out = word
    match = 0
    for entry, name in enumerate(dictionary, 1):
        if s and name.startswith(s):
            out = name
            if len(s) == len(name):
                return entry, out
            if match:
                return 0, out
            match = entry
    return match, out


def decode_parno(parameter: str) -> tuple[int, str]:
    """wcs_decode_parno: the parameter in upper case, looked up."""
    return strdic(parameter.upper(), WCSPARS)


def getaxes(text: str, max_naxes: int = IM_MAXDIM) -> list[int]:
    """wcs_getaxes: decode_ranges, then up to max_naxes numbers."""
    from .odrecords import decode_ranges, get_next_number
    if not text:
        return []
    try:
        ranges, _ = decode_ranges(text, MAX_NRANGES)
    except Exception:  # noqa: BLE001 -- IRAF's ERR
        return []
    out: list[int] = []
    axis = 0
    while len(out) < max_naxes:
        nxt = get_next_number(ranges, axis)
        if nxt is None:
            break
        axis = nxt
        out.append(axis)
    return out


def decode_axlist(parno: int, ax1: str, ax2: str, max_naxes: int = IM_MAXDIM):
    """wcs_decode_axlist: (ok, axes1, axes2)."""
    a1 = getaxes(ax1, max_naxes)
    if not a1 or len(a1) > max_naxes or a1[0] < 1 or a1[-1] > max_naxes:
        return False, a1, []
    if parno in (3, 5):
        a2 = getaxes(ax2, max_naxes)
        if not ax2:
            return True, a1, []
        if not a2 or a2[0] < 0 or a2[-1] > max_naxes:
            return False, a1, a2
        return True, a1, a2
    return True, a1, list(a1)


def axes_message(ok_axes1, a1, a2, limit) -> str:
    """The batch mode's messages for lists that do not decode."""
    if not a1:
        return "Error decoding axes1 list"
    if a1[0] < 1 or a1[-1] > limit:
        return f"The axes1 values must be >= 1 and <= {limit}"
    if not a2:
        return "Error decoding axes2 list"
    return f"The axes2 values must be >= 1 and <= {limit}"


# ------------------------------------------------------------ MWCS helpers

def mw_open(ndim: int) -> Mwcs:
    """mw_open (NULL, ndim): physical and logical, physical current."""
    sbuf: list = []
    physical = System("physical", ndim, sbuf=sbuf)
    physical.swattrs(0, "system", "physical")
    for i in range(1, ndim + 1):
        physical.swtype([i], "linear")
    logical = System("logical", ndim, sbuf=sbuf)
    logical.swattrs(0, "system", "logical")
    for i in range(1, ndim + 1):
        logical.swtype([i], "linear")
    logical.w, logical.cd = np.zeros(ndim), np.eye(ndim)
    return Mwcs(ndim, np.zeros(ndim), np.eye(ndim), [physical, logical], 0)


def newsystem(mw: Mwcs, name: str, ndim: int) -> None:
    sbuf = mw.systems[0].sbuf
    s = System(name, ndim, sbuf=sbuf)
    s.swattrs(0, "system", name)
    s.name = imwcs.refstr(sbuf, name)
    mw.systems.append(s)
    mw.current = len(mw.systems) - 1


def ssystem(mw: Mwcs, name: str) -> bool:
    """mw_ssystem: False where IRAF raises 'WCS not found'."""
    if name == "world":
        mw.current = 2 if len(mw.systems) >= 3 else 0
        return True
    for i, s in enumerate(mw.systems):
        if s.name == name:
            mw.current = i
            return True
    return False


def gwterm(mw: Mwcs):
    wp = mw.wcs
    n = mw.ndim
    r = np.zeros(n) if wp.r is None else np.array(wp.r, dtype=float)
    w = np.zeros(n) if wp.w is None else np.array(wp.w, dtype=float)
    cd = np.eye(n) if wp.cd is None else np.array(wp.cd, dtype=float)
    return r, w, cd


def _logical(mw: Mwcs):
    """r, w and cd in the logical frame, with ltv and ltm, as t_wcsedit has them."""
    r, w, cd = gwterm(mw)
    ltm, ltv = mw.ltm.copy(), mw.ltv.copy()
    nr = _vmul(ltm, r) + ltv
    ncd = _mmul(cd, imwcs.invertd(ltm))
    return nr, w, ncd, ltm, ltv


def install(mw: Mwcs, nr, w, ncd, ltm, ltv, header) -> None:
    """mw_sltermd, then the wterm back from the logical frame, mw_saveim."""
    mw.ltm, mw.ltv = np.array(ltm, dtype=float), np.array(ltv, dtype=float)
    cd = _mmul(ncd, mw.ltm)
    iltm = imwcs.invertd(mw.ltm)
    r = _vmul(iltm, np.asarray(nr) - mw.ltv)
    wp = mw.wcs
    wp.r, wp.w, wp.cd = r, np.array(w, dtype=float), cd
    imwcs.saveim(mw, header)


def reset_physical(mw: Mwcs, header) -> None:
    """wcsreset wcs=physical: the lterm folded into the wterm, then unity."""
    r, w, cd = gwterm(mw)
    nr = _vmul(mw.ltm, r) + mw.ltv
    ncd = _mmul(cd, imwcs.invertd(mw.ltm))
    wp = mw.wcs
    wp.r, wp.w, wp.cd = nr, w, ncd
    mw.ltm = np.eye(mw.ndim)
    mw.ltv = np.zeros(mw.ndim)
    imwcs.saveim(mw, header)


def clear_wcs(header, ndim: int) -> None:
    """wcsreset wcs=world (or the image's system): mw_open and mw_saveim."""
    imwcs.saveim(mw_open(ndim), header)


# ------------------------------------------------------------ the edit

def _num(value: str):
    return iraffmt.ctod(value)


def _set_flat(m: np.ndarray, p: int, q: int, value: float) -> None:
    """Fortran m[p,q] of an ndim x ndim array: row form m.flat[(q-1)n+(p-1)];
    beyond the array (IRAF writes outside it) nothing."""
    n = m.shape[0]
    k = (q - 1) * n + (p - 1)
    if 0 <= k < n * n:
        m.flat[k] = value


def _set_vec(v: np.ndarray, axis: int, value: float) -> None:
    if 1 <= axis <= v.size:
        v[axis - 1] = value


def edit(mw: Mwcs, parno: int, a1, a2, value: str, ltv, ltm, w, r, cd) -> None:
    """wcs_edit."""
    if parno in (1, 2, 3, 4, 5):
        d = _num(value)
        if d is None:
            return
        if parno == 1:
            for a in a1:
                _set_vec(w, a, d)
        elif parno == 2:
            for a in a1:
                _set_vec(r, a, d)
        elif parno == 3:
            if not a2:
                for a in a1:
                    _set_flat(cd, a, a, d)
            else:
                for a in a1:
                    for b in a2:
                        _set_flat(cd, b, a, d)
        elif parno == 4:
            for a in a1:
                _set_vec(ltv, a, d)
        else:
            if not a2:
                for a in a1:
                    _set_flat(ltm, a, a, d)
            else:
                for a in a1:
                    for b in a2:
                        _set_flat(ltm, a, b, d)
        return
    wp = mw.wcs
    if parno == 6:
        for a in a1:
            wp.swtype([a], value)
            wp.swattrs(a, "wtype", value)
        return
    name = {7: "axtype", 8: "units", 9: "label", 10: "format"}.get(parno)
    if name:
        for a in a1:
            wp.swattrs(a, name, value)


def _g(v) -> str:
    return iraffmt.printf(float(v), "g", width=8, double=True).rjust(8)


def _attr(mw: Mwcs, axis: int, name: str) -> str:
    v = mw.wcs.gwattrs(axis, name)
    return "" if v is None else str(v)


def _rows(mw: Mwcs, parno: int, ltv, ltm, w, r, cd) -> list[str]:
    n = mw.ndim
    out = []
    if parno == 1:
        out.append("   CRVAL  " + "".join(_g(w[i]) + "  " for i in range(n)))
    elif parno == 2:
        out.append("   CRPIX  " + "".join(_g(r[i]) + "  " for i in range(n)))
    elif parno == 3:
        for i in range(1, n + 1):
            out.append(f"   CD {i}   " + "".join(_g(cd.flat[(i - 1) * n + (j - 1)]) + "  "
                                               for j in range(1, n + 1)))
    elif parno == 4:
        out.append("   LTV    " + "".join(_g(ltv[i]) + "  " for i in range(n)))
    elif parno == 5:
        for i in range(1, n + 1):
            out.append(f"   LTM {i}  " + "".join(_g(ltm.flat[(j - 1) * n + (i - 1)]) + "  "
                                               for j in range(1, n + 1)))
    else:
        label, name = {6: ("WTYPE ", "wtype"), 7: ("AXTYPE", "axtype"),
                       8: ("UNITS ", "units"), 9: ("LABEL ", "label"),
                       10: ("FORMAT", "format")}[parno]
        out.append(f"   {label} " + "".join(f"{_attr(mw, i, name):>8}  "
                                             for i in range(1, n + 1)))
    return out


def _head(mw: Mwcs, image: str, system: str) -> list[str]:
    return ["", f"IMAGE: {image}  CURRENT WCS: {system}",
            "   AXIS   " + "".join(f"{i:8d}  " for i in range(1, mw.ndim + 1))]


def show(mw: Mwcs, image, system, ltv, ltm, w, r, cd) -> list[str]:
    """wcs_show: the lines it prints (the blank first and last included)."""
    out = _head(mw, image, system)
    for parno in range(1, 11):
        out += _rows(mw, parno, ltv, ltm, w, r, cd)
    return out + [""]


def pshow(mw: Mwcs, parno, image, system, ltv, ltm, w, r, cd) -> list[str]:
    return _head(mw, image, system) + _rows(mw, parno, ltv, ltm, w, r, cd) + [""]


_WORD = re.compile(r'\s*("([^"]*)"?|\'([^\']*)\'?|\S+)')


def gargwrds(line: str) -> list[str]:
    """gargwrd, as often as there are words: a quoted string is one."""
    out = []
    for m in _WORD.finditer(line):
        if not m.group(1):
            continue
        if m.group(2) is not None:
            out.append(m.group(2))
        elif m.group(3) is not None:
            out.append(m.group(3))
        else:
            out.append(m.group(1))
    return out


def iedit(mw: Mwcs, image, system, ltv, ltm, w, r, cd, commands, verbose,
          helptext: str) -> tuple[bool, list[str]]:
    """wcs_iedit, over the lines of the commands file: (update, what it printed)."""
    out: list[str] = []
    if verbose:
        out += show(mw, image, system, ltv, ltm, w, r, cd)
    n = mw.ndim
    for line in commands:
        words = gargwrds(line)
        if not words:
            continue
        cmd, word = strdic(words[0], WCSCMDS)
        if cmd == 1:
            out += helptext.splitlines()
            continue
        if cmd == 2:
            out += show(mw, image, system, ltv, ltm, w, r, cd)
            continue
        if cmd == 3:
            return True, out
        if cmd == 4:
            return False, out
        value = words[1] if len(words) > 1 else ""
        ax1 = words[2] if len(words) > 2 else ""
        ax2 = words[3] if len(words) > 3 else ""
        parno, pname = decode_parno(word)
        if parno <= 0:
            out.append(f"{pname} is not a legal WCS parameter")
            continue
        if len(words) < 2:
            out += pshow(mw, parno, image, system, ltv, ltm, w, r, cd)
            continue
        ok, a1, a2 = decode_axlist(parno, ax1, ax2)
        if ok:
            edit(mw, parno, a1, a2, value, ltv, ltm, w, r, cd)
            if verbose:
                out += pshow(mw, parno, image, system, ltv, ltm, w, r, cd)
        elif not a1:
            out.append("Error decoding axes1 list")
        elif a1[0] < 1 or a1[-1] > n:
            out.append(f"The axes1 values must be >= 1 and <= {n}")
        elif not a2:
            out.append("Error decoding axes2 list")
        elif a2[0] < 1 or a2[-1] > n:
            out.append(f"The axes1 values must be >= 1 and <= {n}")
    return False, out
