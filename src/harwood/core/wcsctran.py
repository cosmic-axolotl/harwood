"""IRAF's images.imcoords.wcsctran, pkg/images/imcoords/src/t_wcsctran.x, with
the pieces of IMIO and MWCS it leans on: an image section as imisec decodes it
(the offset and step of each axis, the axes a single index drops) and as
iw_setaxmap applies it to the WCS (mw_translated, the axis map).

wcsctran reads columns of a text file, carries them from one of the image's
systems (logical, tv, physical, world) to another, and writes each line back
with those columns replaced, at least as many digits as they came with.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

from . import imwcs, liststr, mwctran
from .wcsedit import strdic

IM_MAXDIM = 7
MAX_FIELDS = 100
INDEFD = 1.6e308
WT_UNITSTR = ("hours", "native")
WT_UHOURS, WT_UNATIVE = 1, 2
WT_WCSSTR = ("logical", "tv", "physical", "world")
WT_LOGICAL, WT_TV, WT_PHYSICAL, WT_WORLD = 1, 2, 3, 4


class ImioError(ValueError):
    """imerr on a section."""


# ------------------------------------------------------------------ IMIO


def _ctol(s: str, ip: int):
    j = ip
    while j < len(s) and s[j] in " \t":
        j += 1
    k = j
    if k < len(s) and s[k] in "+-":
        k += 1
    m = k
    while m < len(s) and s[m].isdigit():
        m += 1
    if m == k:
        return None, ip
    return int(s[j:m]), m


def imisec(section: str, lens: list[int]):
    """imisec: (voff, vstep, vmap, logical lengths) along the physical axes
    (lens in IRAF's order, NAXIS1 first); vmap[logical] = physical, 1-based
    lists padded at index 0. None for no section."""
    nphys = len(lens)
    voff = [0] * (nphys + 1)
    vstep = [1] * (nphys + 1)
    vmap = list(range(nphys + 1))
    llen = [0] + list(lens)
    if not section:
        return None
    if section[0] != "[":
        raise ImioError(f"Image section specification syntax error ({section})")
    ip = 1
    while ip < len(section) and section[ip] in " \t":
        ip += 1
    if ip < len(section) and section[ip] == "]":
        return voff, vstep, vmap, nphys, llen
    subs = []
    while len(subs) < IM_MAXDIM and ip < len(section) and section[ip] != "]":
        x1, x2, step = "FIRST", "LAST", 1
        while ip < len(section) and section[ip] in " \t":
            ip += 1
        t, k = _ctol(section, ip)
        if t is not None:
            ip = k
            x1 = t
            if ip < len(section) and section[ip] == ":":
                ip += 1
                x2, k = _ctol(section, ip)
                if x2 is None:
                    raise ImioError(f"Image section specification syntax error ({section})")
                ip = k
            else:
                x2 = x1
        elif ip < len(section) and section[ip] == "-":
            x1, x2 = "LAST", "FIRST"
            ip += 1
            if ip < len(section) and section[ip] == "*":
                ip += 1
        elif ip < len(section) and section[ip] == "*":
            ip += 1
        while ip < len(section) and section[ip] in " \t":
            ip += 1
        if ip < len(section) and section[ip] == ":":
            ip += 1
            step, k = _ctol(section, ip)
            if step is None or step == 0:
                raise ImioError(f"Image section specification syntax error ({section})")
            ip = k
        subs.append([x1, x2, step])
        while ip < len(section) and section[ip] in " \t":
            ip += 1
        if ip < len(section) and section[ip] == ",":
            ip += 1
        elif ip < len(section) and section[ip] == "]":
            pass
        else:
            raise ImioError(f"Image section specification syntax error ({section})")
    for _ in range(len(subs), nphys):
        subs.append([1, 1, 1])
    for dim in range(nphys, len(subs)):
        if subs[dim][0] != 1 or subs[dim][1] != 1:
            raise ImioError("Too many subscripts in image section")
    nlog = 0
    for dim in range(1, nphys + 1):
        x1, x2, step = subs[dim - 1]
        x1 = lens[dim - 1] if x1 == "LAST" else (1 if x1 == "FIRST" else x1)
        x2 = lens[dim - 1] if x2 == "LAST" else (1 if x2 == "FIRST" else x2)
        if x1 > x2 and step > 0:
            step = -step
        n = int((x2 - x1) / step) + 1
        if n <= 0:
            raise ImioError("Illegal step in image section")
        llen[dim] = n
        voff[dim] = x1 - step
        vstep[dim] = step
        if x1 != x2:
            nlog += 1
            vmap[nlog] = dim
            llen[nlog] = llen[dim]
    if nlog == 0:
        nlog = 1
        vmap[1] = 1
        llen[1] = 1
    return voff, vstep, vmap, nlog, llen


def translated(mw: imwcs.Mwcs, ltv_1, ltm, ltv_2, ndim: int) -> None:
    """mw_translated (axis map not in use): the Lterm composed with
    p' = ltm . (p - ltv_1) + ltv_2, through mw_axtran; ltm in Fortran
    order, ltm[i][j] for ltm[i+1,j+1]."""
    if ndim > mw.ndim:
        raise imwcs.MwcsError("Bad dimension for MWCS (mw_translate)")
    ltv = []
    for j in range(ndim):
        v = ltv_2[j]
        for i in range(ndim):
            v = v + ltm[i][j] * (-ltv_1[i])
        ltv.append(v)
    o_ltm = mw.ltm.copy()
    o_ltv = mw.ltv.copy()
    # Fortran o_ltm[a, b] is the row form's [b - 1, a - 1].
    for j in range(ndim):
        for i in range(ndim):
            v = 0.0
            for k in range(ndim):
                v = v + ltm[k][j] * o_ltm[k, i]
            mw.ltm[j, i] = v
    for j in range(ndim):
        v = ltv[j]
        for i in range(ndim):
            v = v + ltm[i][j] * o_ltv[i]
        mw.ltv[j] = v


def setaxmap(mw: imwcs.Mwcs, sect) -> list[int]:
    """iw_setaxmap: the section applied to the Lterm; returns axno, the
    logical axis of each physical one (0 for an axis the section drops, or that
    was cut from the image before, as WAXMAP says)."""
    wcsdim = mw.ndim
    axno = [a for a, _ in mw.axmap] if mw.axmap else list(range(1, wcsdim + 1))
    if sect is None:
        return axno
    voff, vstep, vmap, nlog, _ = sect
    if mw.axmap:                            # the section's axes among the world system's
        voff = [0] + [voff[a] if 0 < a < len(voff) else 0 for a in axno]
        vstep = [0] + [vstep[a] if 0 < a < len(vstep) else 1 for a in axno]
    ndim = len(voff) - 1
    ltm = [[0.0] * ndim for _ in range(ndim)]
    ltv_2 = [0.0] * ndim
    for i in range(1, ndim + 1):
        v = 1.0 if vstep[i] == 0 else 1.0 / vstep[i]
        ltm[i - 1][i - 1] = v
        ltv_2[i - 1] = -(voff[i] * v)
    translated(mw, [0.0] * ndim, ltm, ltv_2, ndim)
    sax = [0] * (max(ndim, len(vmap)) + 1)
    for j in range(1, ndim + 1):
        for i in range(1, nlog + 1):
            if vmap[i] == j:
                sax[j] = i
                break
    out = []
    for i in range(1, wcsdim + 1):
        out.append(sax[axno[i - 1]] if i <= ndim else 0)
    return out


# ---------------------------------------------------------------- parsing


def _ctotok(s: str, ip: int):
    """ctotok, the token classes wt_getlabels tells apart: (kind, text, ip)."""
    while ip < len(s) and s[ip] in " \t":
        ip += 1
    if ip >= len(s):
        return "eos", "", ip
    ch = s[ip]
    if ch.isdigit() or (ch == "." and ip + 1 < len(s) and s[ip + 1].isdigit()):
        j = ip
        while ip < len(s) and (s[ip].isalnum() or s[ip] == "."):
            ip += 1
        return "number", s[j:ip], ip
    if ch.isalpha() or ch == "_":
        j = ip
        while ip < len(s) and (s[ip].isalnum() or s[ip] in "_.$"):
            ip += 1
        return "identifier", s[j:ip], ip
    if ch == '"':
        j = ip + 1
        ip = j
        while ip < len(s) and s[ip] != '"':
            ip += 1
        text = s[j:ip]
        return "string", text, min(ip + 1, len(s))
    if ch == "'":
        return "charcon", "'", ip + 1
    if ch in ",;:()[]{}":
        return "punctuation", ch, ip + 1
    if ch in "+-*/=<>!&|^~%":
        return "operator", ch, ip + 1
    return "unknown", ch, ip + 1


def getlabels(text: str) -> list[str]:
    """wt_getlabels over the whole list, until EOF."""
    out, ip = [], 0
    while True:
        label = ""
        while ip < len(text):
            kind, tok, ip = _ctotok(text, ip)
            if tok == "":
                continue
            if kind in ("unknown", "charcon"):
                break
            if kind == "punctuation" and tok == ",":
                if label == "":
                    continue
                break
            label = tok
            break
        if ip >= len(text) and label == "":
            return out
        out.append(label)


def _ctoi(text: str):
    v, _ = _ctol(text, 0)
    return v


def columns_list(text: str) -> list[int]:
    out = []
    for label in getlabels(text):
        v = _ctoi(label)
        if v is None:
            break
        out.append(v)
    return out


def units_list(text: str) -> list[int]:
    out = []
    for label in getlabels(text):
        i, _ = strdic(label, WT_UNITSTR)
        if i <= 0:
            break
        out.append(i)
    return out + [WT_UNATIVE] * (IM_MAXDIM - len(out))


def formats_list(text: str) -> list[str | None]:
    """sscan/gargwrd: the words, None once a scan fails."""
    words = text.split()
    return [words[i] if i < len(words) else None for i in range(IM_MAXDIM)]


# -------------------------------------------------------------- transform


def transform(lines, write, warn, filename, columns, units, ndim, inwcs, outwcs,
              ct, axno, fmts, wcsndim, min_sigdigits) -> None:
    """wt_transform."""
    paxno = list(axno)
    if outwcs == WT_LOGICAL and ndim < wcsndim:
        laxno = []
        for i in range(1, ndim + 1):
            k = 0
            for j in range(1, wcsndim + 1):
                if paxno[j - 1] == i:
                    k = j
                    break
            laxno.append(k)
        laxno += [0] * (wcsndim - ndim)
    else:
        laxno = list(range(1, wcsndim + 1))
    voff, vstep = ct["voff"], ct["vstep"]
    nread = ndim if (inwcs == WT_LOGICAL and ndim < wcsndim) else wcsndim
    nwrite = ndim if (outwcs == WT_LOGICAL and ndim < wcsndim) else wcsndim
    outcoo = [INDEFD] * wcsndim
    for nline, inbuf in enumerate(lines, 1):
        stripped = inbuf.lstrip(" \t")
        if stripped.startswith("#") or stripped in ("", "\n"):
            write(inbuf)
            continue
        linebuf = liststr.detab(inbuf)
        pos = liststr.find_fields(linebuf)
        nfields = len(pos) - 1
        if nfields > MAX_FIELDS:
            pos = pos[:MAX_FIELDS + 1]
            nfields = MAX_FIELDS
        nsig = [0] * wcsndim
        incoo = [0.0] * wcsndim
        bad = False
        for ip in range(1, nread + 1):
            if columns[ip - 1] > nfields:
                warn(f"\tNot enough fields in file {filename} line {nline}\n")
                write(linebuf)
                bad = True
                break
            value, ns = liststr.get_num(linebuf[pos[columns[ip - 1] - 1]:], True)
            if value is None or value == INDEFD:
                warn(f"\tBad value in file {filename} line {nline} column {ip}\n")
                write(linebuf)
                bad = True
                break
            incoo[ip - 1], nsig[ip - 1] = value, ns
        if bad:
            continue
        if inwcs == WT_TV:
            for i in range(nread):
                incoo[i] = (incoo[i] - voff[i]) / vstep[i]
        elif inwcs == WT_WORLD:
            for i in range(nread):
                if units[i] == WT_UHOURS:
                    incoo[i] = 15.0 * incoo[i]
        if nread < wcsndim:
            lin = [1.0 if paxno[i] == 0 else incoo[paxno[i] - 1] for i in range(wcsndim)]
        else:
            lin = incoo
        outcoo = ct["ct"].ctran(lin)
        if outwcs == WT_TV:
            for i in range(wcsndim):
                k = laxno[i]
                if k != 0:
                    outcoo[k - 1] = outcoo[k - 1] * vstep[k - 1] + voff[k - 1]
        write(apack_line(linebuf, pos, columns, nread, outcoo, laxno, fmts, nsig,
                         nwrite, min_sigdigits))


def apack_line(line, pos, cin, ncin, coords, laxno, fmts, nsig, ncout,
               min_sigdigits) -> str:
    """rg_apack_lined."""
    out = ""
    nfields = len(pos) - 1
    width = 0
    for n in range(1, nfields + 1):
        width = pos[n] - pos[n - 1]
        cfptr = 0
        for cf in range(1, ncin + 1):
            if cin[cf - 1] == n:
                cfptr = cf
                break
        if cfptr != 0:
            k = laxno[cfptr - 1]
            if k == 0:
                continue
            text = liststr.format_field(coords[k - 1], fmts[k - 1], nsig[k - 1], width,
                                        min_sigdigits)
        else:
            text = line[pos[n - 1]:pos[n - 1] + width]
        if n > 1 and text[:1] and text[:1] not in " \t":
            out += " "
        out += text
    for cfptr in range(ncin + 1, ncout + 1):
        k = laxno[cfptr - 1]
        if k == 0:
            continue
        text = liststr.format_field(coords[k - 1], fmts[k - 1], nsig[k - 1], width,
                                    min_sigdigits)
        if text[:1] not in (" ", "\t"):
            out += " "
        out += text
    return out + "\n"


# -------------------------------------------------------------------- task


def prepare(header, section: str, inwcs: int, outwcs: int, names: tuple[str, str],
            formats: str):
    """The per-image part of t_wcsctran before wt_transform: (ndim, wcsndim,
    transform dict, axno, formats), or raise MwcsError/ImioError."""
    naxis = int(header.get("NAXIS", 0))
    lens = [int(header.get(f"NAXIS{i}", 1)) for i in range(1, naxis + 1)]
    sect = imisec(section, lens) if section else None
    ndim = sect[3] if sect else naxis
    mw = imwcs.loadim(header)
    axno = setaxmap(mw, sect)
    iwcs, owcs = names
    a = "logical" if inwcs == WT_TV else iwcs
    b = "logical" if outwcs == WT_TV else owcs
    ct = mwctran.sctran(mw, a, b, list(range(1, mw.ndim + 1)))
    wcsndim = mw.ndim
    if ndim == 0:
        ndim = wcsndim
    fmts = []
    words = formats_list(formats)
    failed = False
    for i in range(1, IM_MAXDIM + 1):
        w = None if failed else words[i - 1]
        if w is None:
            failed = True
        if w is None or w == "":
            if outwcs == WT_WORLD:
                v = mw.wcs.gwattrs(i, "format") if i <= mw.ndim else None
                fmts.append(v or "")
            else:
                fmts.append("")
        else:
            fmts.append(w)
    if sect:
        voff = [float(sect[0][sect[2][i]]) for i in range(1, ndim + 1)]
        vstep = [float(sect[1][sect[2][i]]) for i in range(1, ndim + 1)]
    else:
        voff, vstep = [0.0] * ndim, [1.0] * ndim
    voff += [0.0] * (wcsndim - len(voff))
    vstep += [1.0] * (wcsndim - len(vstep))
    return ndim, wcsndim, {"ct": ct, "voff": voff, "vstep": vstep}, axno, fmts
