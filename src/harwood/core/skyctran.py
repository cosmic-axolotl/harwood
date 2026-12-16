"""IRAF's images.imcoords.skyctran, pkg/images/imcoords/src/skyctran.x and
t_skyctran.x: celestial coordinates carried from one sky system to another
(fk4, fk5, icrs, apparent, ecliptic, galactic, supergalactic, at their
equinoxes and epochs), or between an image's pixels and the sky, for the
columns of a text file or for a grid of points.

The image systems come from sk_decwcs: a first word that opens as an image
is the image (with its section, as IMIO and iw_setaxmap apply it), the second
its pixel system (logical, tv, physical or world); anything else is decoded
as a sky system by sk_strwcs.

The interactive modes -- the terminal (STDIN that is not redirected) and the
image cursor (input imcursor) -- are not here.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

from . import imwcs, liststr, mwctran
from . import skywcs as SK
from . import slalib as sl
from .apphot_text import fprintf
from .wcsctran import ImioError, imisec, setaxmap

MAX_FIELDS = 100
INDEFD = SK.INDEFD
PIXTYPE_LOGICAL, PIXTYPE_TV, PIXTYPE_PHYSICAL, PIXTYPE_WORLD = 1, 2, 3, 4
DEGREES, RADIANS, HOURS = SK.DEGREES, SK.RADIANS, SK.HOURS
LNG_UNITS = ("degrees", "radians", "hours")
LAT_UNITS = ("degrees", "radians")
PIXELS = (PIXTYPE_LOGICAL, PIXTYPE_TV, PIXTYPE_PHYSICAL)
HALFPI = 1.5707963267948966
TWOPI = 6.283185307179586


# math.h's RADIAN is an SPP real: DEGTORAD and RADTODEG work with its single
# precision value.
degtorad, radtodeg = mwctran.degtorad, mwctran.radtodeg


# ------------------------------------------------------------- sk_decwcs


class Sky:
    """A decoded system: the coordinate structure and, for an image, its
    MWCS and the physical axes of its logical x and y."""

    def __init__(self, stat, mw, coo, physax=None):
        self.stat, self.mw, self.coo = stat, mw, coo
        self.physax = physax


def _open_image(word: str):
    """immap READ_ONLY: (header file name, header, section) or None."""
    from . import images

    if not word:
        return None
    try:
        spec = images.parse(word)
        header = images.read_header(spec)
    except Exception:  # noqa: BLE001 -- immap's error: not an image
        return None
    return str(spec.path), header, (f"[{spec.section}]" if spec.section else "")


def decim(hdrfile: str, header, section: str, wcs: str) -> Sky:
    """sk_decim, with the section as IMIO opens it."""
    coo = SK.Coo(coosystem=f"{hdrfile} {wcs}")
    naxis = int(header.get("NAXIS", 0))
    lens = [int(header.get(f"NAXIS{i}", 1)) for i in range(1, naxis + 1)]
    sect = imisec(section, lens) if section else None
    try:
        mw = imwcs.loadim(header)
        axno = setaxmap(mw, sect)
    except imwcs.MwcsError:
        coo.ctype = coo.radecsys = 0
        coo.equinox = coo.epoch = INDEFD
        coo.wtype = 0
        coo.pixtype = PIXTYPE_LOGICAL
        coo.status = SK.ERR
        return Sky(SK.ERR, None, coo)
    if sect is None and mw.axmap:
        axno = [a for a, _v in mw.axmap]
    coo.pixtype = SK.strdic(wcs, SK.PIXTYPE_LIST)
    if coo.pixtype <= 0:
        coo.pixtype = PIXTYPE_LOGICAL
    (stat, coo.ctype, coo.plngax, coo.platax, coo.wtype, coo.radecsys, coo.equinox,
     coo.epoch) = SK.imwcs(header, mw)
    physax = None
    if stat == SK.OK:
        if coo.ctype == SK.EQUATORIAL:
            coo.nlngunits, coo.nlatunits = HOURS, DEGREES
        else:
            coo.nlngunits, coo.nlatunits = DEGREES, DEGREES
        lx, ly = axno[coo.plngax - 1], axno[coo.platax - 1]
        coo.xlax, coo.ylax = (lx, ly) if lx < ly else (ly, lx)
        if coo.xlax <= 0 or coo.ylax <= 0:
            coo.vxoff = coo.vyoff = 0.0
            coo.vxstep = coo.vystep = 1.0
            coo.nlngax = coo.nlatax = 2048
            stat = SK.ERR
        else:
            if sect is None:
                voff = [0] * (len(lens) + 1)
                vstep = [1] * (len(lens) + 1)
                vmap = list(range(len(lens) + 1))
                llen = [0] + lens
            else:
                voff, vstep, vmap, _n, llen = sect
            # IRAF's own: the offsets through the axis map, the steps not.
            coo.vxoff = float(voff[vmap[coo.xlax]])
            coo.vyoff = float(voff[vmap[coo.ylax]])
            coo.vxstep = float(vstep[coo.xlax])
            coo.vystep = float(vstep[coo.ylax])
            coo.nlngax = llen[coo.xlax]
            coo.nlatax = llen[coo.ylax]
            phys = {a: i + 1 for i, a in enumerate(axno) if a > 0}
            physax = (phys.get(coo.xlax, coo.xlax), phys.get(coo.ylax, coo.ylax))
    else:
        mw = None
        coo.xlax, coo.ylax = 1, 2
        coo.nlngax = coo.nlatax = 2048
        coo.vxoff = coo.vyoff = 0.0
        coo.vxstep = coo.vystep = 1.0
        coo.nlngunits = coo.nlatunits = DEGREES
    coo.status = stat
    return Sky(stat, mw, coo, physax)


def decwcs(instr: str, imcoo=None) -> Sky:
    """sk_decwcs: an image and its pixel system, or a sky system (the image
    geometry then taken from imcoo when given)."""
    words = instr.split()
    image = _open_image(words[0] if words else "")
    if image is None:
        coo = SK.decwstr(instr, imcoo)
        return Sky(coo.status, None, coo)
    hdrfile, header, section = image
    try:
        return decim(hdrfile, header, section, words[1] if len(words) > 1 else "")
    except ImioError:
        coo = SK.decwstr(instr, imcoo)
        return Sky(coo.status, None, coo)


# ---------------------------------------------------------- transforms


def _ctran(sky: Sky, s1: str, s2: str):
    axes = list(sky.physax) if sky.physax else [sky.coo.xlax, sky.coo.ylax]
    return mwctran.sctran(sky.mw, s1, s2, sorted(axes))


def ictran(sky: Sky):
    """sk_ictran."""
    if sky.mw is None or sky.coo.pixtype not in PIXELS:
        return None
    try:
        if sky.coo.pixtype == PIXTYPE_PHYSICAL:
            return _ctran(sky, "physical", "world")
        return _ctran(sky, "logical", "world")
    except imwcs.MwcsError as e:
        raise imwcs.MwcsError("Error compiling input mwcs transform") from e


def octran(sky: Sky):
    """sk_octran."""
    if sky.mw is None or sky.coo.pixtype not in PIXELS:
        return None
    try:
        if sky.coo.pixtype == PIXTYPE_PHYSICAL:
            return _ctran(sky, "world", "physical")
        return _ctran(sky, "world", "logical")
    except imwcs.MwcsError as e:
        raise imwcs.MwcsError("Error compiling output mwcs transform") from e


def iunits(sky: Sky, lng: int, lat: int):
    """sk_iunits."""
    if sky.mw is not None and sky.coo.pixtype in PIXELS:
        return DEGREES, DEGREES
    return lng, lat


def ounits(sky: Sky, lng: int, lat: int):
    """sk_ounits."""
    if sky.mw is not None and sky.coo.pixtype in PIXELS:
        return RADIANS, RADIANS
    return lng, lat


def incc(sky: Sky, ct, lngunits, latunits, ilng, ilat):
    """sk_incc: to radians."""
    coo = sky.coo
    if sky.mw is not None:
        if coo.pixtype in (PIXTYPE_LOGICAL, PIXTYPE_PHYSICAL):
            x, y = ilng, ilat
        elif coo.pixtype == PIXTYPE_TV:
            x = (ilng - coo.vxoff) / coo.vxstep
            y = (ilat - coo.vyoff) / coo.vystep
        else:
            x = y = None
        if x is None:
            olng, olat = ilng, ilat
        elif ct is None:
            olng, olat = x, y
        elif coo.plngax < coo.platax:
            olng, olat = ct.c2(x, y)
        else:
            olat, olng = ct.c2(x, y)
    else:
        olng, olat = ilng, ilat
    if lngunits == HOURS:
        olng = degtorad(15.0 * olng)
    elif lngunits == DEGREES:
        olng = degtorad(olng)
    if latunits == HOURS:
        olat = degtorad(15.0 * olat)
    elif latunits == DEGREES:
        olat = degtorad(olat)
    return olng, olat


def outcc(sky: Sky, ct, lngunits, latunits, ilng, ilat, olng, olat):
    """sk_outcc; olng and olat come in as they were, since a radian unit
    leaves them as they were."""
    coo = sky.coo
    if sky.mw is None or ct is None:
        if lngunits == HOURS:
            olng = radtodeg(ilng / 15.0)
        elif lngunits == DEGREES:
            olng = radtodeg(ilng)
        if latunits == HOURS:
            olat = radtodeg(ilat / 15.0)
        elif latunits == DEGREES:
            olat = radtodeg(ilat)
        return olng, olat
    if coo.pixtype in (PIXTYPE_LOGICAL, PIXTYPE_PHYSICAL, PIXTYPE_TV):
        tlng, tlat = radtodeg(ilng), radtodeg(ilat)
        if coo.plngax < coo.platax:
            olng, olat = ct.c2(tlng, tlat)
        else:
            olng, olat = ct.c2(tlat, tlng)
        if coo.pixtype == PIXTYPE_TV:
            olng = olng * coo.vxstep + coo.vxoff
            olat = olat * coo.vystep + coo.vyoff
        return olng, olat
    if coo.plngax > coo.platax:
        olng, olat = ilat, ilng
        if lngunits == HOURS:
            olat = radtodeg(olat / 15.0)
        elif lngunits == DEGREES:
            olat = radtodeg(olat)
        if latunits == HOURS:
            olng = radtodeg(olng / 15.0)
        elif latunits == DEGREES:
            olng = radtodeg(olng)
        return olng, olat
    if lngunits == HOURS:
        olng = radtodeg(ilng / 15.0)
    elif lngunits == DEGREES:
        olng = radtodeg(ilng)
    if latunits == HOURS:
        olat = radtodeg(ilat / 15.0)
    elif latunits == DEGREES:
        olat = radtodeg(ilat)
    return olng, olat


# ------------------------------------------------------------- formats


def _default_format(pixtype: int, units: int) -> str:
    if pixtype in PIXELS:
        return "%10.3f"
    return {HOURS: "%12.3h", DEGREES: "%12.2h", RADIANS: "%13.7g"}.get(units, "")


def iformats(cin: Sky, lngfmt, latfmt, lngunits, latunits):
    """sk_iformats."""
    def one(fmt, units):
        if fmt:
            return fmt
        if cin.coo.status == SK.ERR:
            return "%10.3f"
        return _default_format(cin.coo.pixtype, units)
    return one(lngfmt, lngunits), one(latfmt, latunits)


def oformats(cin: Sky, cout: Sky, lngfmt, latfmt, lngunits, latunits):
    """sk_oformats."""
    def one(fmt, units):
        if fmt:
            return fmt
        if cin.coo.status == SK.ERR:
            return "%10.3f"
        sptype = cin.coo.pixtype if cout.coo.status == SK.ERR else cout.coo.pixtype
        return _default_format(sptype, units)
    return one(lngfmt, lngunits), one(latfmt, latunits)


def _units(sky: Sky, given: int, lat: bool) -> int:
    if given > 0:
        return given
    return sky.coo.nlatunits if lat else sky.coo.nlngunits


# -------------------------------------------------------------- the modes


def listran(lines, write, warn, filename, cin: Sky, cout: Sky, cols, units, fmts,
            min_sigdigits, transform) -> None:
    """sk_listran: cols (lng, lat, plng, plat, px, rv), None for INDEF;
    units (ilng, ilat, olng, olat), 0 for the system's own; fmts (olng, olat)."""
    try:
        ctin = ictran(cin)
        ctout = octran(cout)
    except imwcs.MwcsError:
        return
    lngcol, latcol, plngcol, platcol, pxcol, rvcol = cols
    til = _units(cin, units[0], False)
    tia = _units(cin, units[1], True)
    tol = _units(cout, units[2], False)
    toa = _units(cout, units[3], True)
    olngfmt, olatfmt = oformats(cin, cout, fmts[0], fmts[1], tol, toa)
    til, tia = iunits(cin, til, tia)
    tol, toa = ounits(cout, tol, toa)
    for nline, inbuf in enumerate(lines, 1):
        stripped = inbuf.lstrip(" \t")
        if stripped.startswith("#") or stripped in ("", "\n"):
            write(inbuf)
            continue
        linebuf = liststr.detab(inbuf)
        pos = liststr.find_fields(linebuf)[:MAX_FIELDS + 1]
        nfields = len(pos) - 1

        def num(col, linebuf=linebuf, pos=pos):
            return liststr.get_num(linebuf[pos[col - 1]:], True)

        if lngcol > nfields or latcol > nfields:
            warn(f"Not enough fields in file {filename} line {nline}\n")
            write(linebuf)
            continue
        ilng, nsdig_lng = num(lngcol)
        if ilng is None:
            warn(f"Bad x value in file '{filename}' at line {nline}:\n")
            write(linebuf)
            continue
        ilat, nsdig_lat = num(latcol)
        if ilat is None:
            warn(f"Bad y value in file '{filename}' at line {nline}:\n")
            write(linebuf)
            continue
        pilng = pilat = INDEFD
        if plngcol is not None and platcol is not None:
            if plngcol > nfields or platcol > nfields:
                warn(f"Not enough fields in file {filename} line {nline}\n")
                write(linebuf)
                continue
            pilng, nsdig_lng = num(plngcol)
            if pilng is None:
                warn(f"Bad pm value in file '{filename}' at line {nline}:\n")
                write(linebuf)
                continue
            pilat, nsdig_lat = num(platcol)
            if pilat is None:
                warn(f"Bad pm value in file '{filename}' at line {nline}:\n")
                write(linebuf)
                continue
            if pilng == INDEFD or pilat == INDEFD:
                pilng = pilat = INDEFD
        px = 0.0
        if pxcol is not None:
            if pxcol > nfields:
                warn(f"Not enough fields in file {filename} line {nline}\n")
                write(linebuf)
                continue
            px, nsdig_lat = num(pxcol)
            if px is None:
                warn(f"Bad parallax value in file '{filename}' at line {nline}:\n")
                write(linebuf)
                continue
            if px == INDEFD:
                px = 0.0
        rv = 0.0
        if rvcol is not None:
            if rvcol > nfields:
                warn(f"Not enough fields in file {filename} line {nline}\n")
                write(linebuf)
                continue
            rv, nsdig_lat = num(rvcol)
            if rv is None:
                warn(f"Bad radial velocity value in file '{filename}' at line {nline}:\n")
                write(linebuf)
                continue
            if rv == INDEFD:
                rv = 0.0
        olng, olat = incc(cin, ctin, til, tia, ilng, ilat)
        if pilng == INDEFD or pilat == INDEFD:
            pm = (None, None)
        else:
            pilng = degtorad(pilng * 15.0 / 3600.0)
            pilat = degtorad(pilat / 3600.0)
            pilng, pilat = sl.dtps(pilng / 15.0, pilat, 0.0, olat)
            pilng = sl.da1p(pilng)
            pilat = pilat - olat
            pm = (pilng, pilat)
        tlng, tlat = SK.lltran(cin.coo, cout.coo, olng, olat, pm[0], pm[1], px, rv)
        olng, olat = outcc(cout, ctout, tol, toa, tlng, tlat, olng, olat)
        if transform:
            out = liststr.pack_line(linebuf, pos, {lngcol: (olng, olngfmt, nsdig_lng),
                                                   latcol: (olat, olatfmt, nsdig_lat)},
                                    min_sigdigits)
        else:
            out = liststr.append_line(linebuf, [(olng, olngfmt, nsdig_lng),
                                                (olat, olatfmt, nsdig_lat)], min_sigdigits)
        write(out)


def copytran(lines, write, warn, filename, lngcol, latcol, transform) -> None:
    """sk_copytran: a system that did not decode; the line kept, the two
    columns copied after it."""
    if transform:
        for line in lines:
            write(line)
        return
    for nline, inbuf in enumerate(lines, 1):
        stripped = inbuf.lstrip(" \t")
        if stripped.startswith("#") or stripped in ("", "\n"):
            write(inbuf)
            continue
        linebuf = liststr.detab(inbuf)
        pos = liststr.find_fields(linebuf)[:MAX_FIELDS + 1]
        nfields = len(pos) - 1
        if lngcol > nfields or latcol > nfields:
            warn(f"Not enough fields in file {filename} line {nline}\n")
            write(linebuf)
            continue
        if liststr.get_num(linebuf[pos[lngcol - 1]:], True)[0] is None:
            warn(f"Bad x value in file '{filename}' at line {nline}:\n")
            write(linebuf)
            continue
        if liststr.get_num(linebuf[pos[latcol - 1]:], True)[0] is None:
            warn(f"Bad y value in file '{filename}' at line {nline}:\n")
            write(linebuf)
            continue
        xf = linebuf[pos[lngcol - 1]:pos[lngcol]]
        yf = linebuf[pos[latcol - 1]:pos[latcol]]
        write(linebuf.rstrip("\n") + " " + xf + yf + "\n")


def _limits(sky: Sky, units: int, lo, hi, lat: bool):
    coo = sky.coo
    pix = coo.pixtype in PIXELS or coo.ctype == 0
    if lo is None:
        if pix:
            lo = 1.0
        elif lat:
            lo = {HOURS: 0.0, DEGREES: -90.0, RADIANS: -HALFPI}.get(units, 0.0)
        else:
            lo = 0.0
    if hi is None:
        if pix:
            hi = float(coo.nlatax if lat else coo.nlngax)
        elif lat:
            hi = {HOURS: 24.0, DEGREES: 90.0, RADIANS: HALFPI}.get(units, 0.0)
        else:
            hi = {HOURS: 24.0, DEGREES: 360.0, RADIANS: TWOPI}.get(units, 0.0)
    return lo, hi


def grid(write, cin: Sky, cout: Sky, limits, n, units, ifmts, ofmts, transform,
         copy: bool) -> None:
    """sk_grtran, or sk_grcopy when a system did not decode."""
    til = _units(cin, units[0], False)
    tia = _units(cin, units[1], True)
    tol = _units(cout, units[2], False)
    toa = _units(cout, units[3], True)
    ilf, iaf = iformats(cin, ifmts[0], ifmts[1], til, tia)
    olf, oaf = oformats(cin, cout, ofmts[0], ofmts[1], tol, toa)
    ctin = ctout = None
    if not copy:
        try:
            ctin = ictran(cin)
            ctout = octran(cout)
        except imwcs.MwcsError:
            return
        til, tia = iunits(cin, til, tia)
        tol, toa = ounits(cout, tol, toa)
    fmt = f"{olf} {oaf}\n" if transform else f"{ilf} {iaf}  {olf} {oaf}\n"
    lng1, lng2 = _limits(cin, til, limits[0], limits[1], False)
    lat1, lat2 = _limits(cin, tia, limits[2], limits[3], True)
    nlng, nlat = n
    lngstep = 0.0 if nlng == 1 else (lng2 - lng1) / (nlng - 1)
    latstep = 0.0 if nlat == 1 else (lat2 - lat1) / (nlat - 1)
    if copy:
        y = lat1
        for _j in range(nlat):
            x = lng1
            for _i in range(nlng):
                write(fprintf(fmt, x, y) if transform else fprintf(fmt, x, y, x, y))
                x = x + lngstep
            y = y + latstep
        return
    olng = olat = 0.0
    for j in range(1, nlat + 1):
        ilat = lat1 + (j - 1) * latstep
        for i in range(1, nlng + 1):
            ilng = lng1 + (i - 1) * lngstep
            olng, olat = incc(cin, ctin, til, tia, ilng, ilat)
            tlng, tlat = SK.lltran(cin.coo, cout.coo, olng, olat, None, None, 0.0, 0.0)
            olng, olat = outcc(cout, ctout, tol, toa, tlng, tlat, olng, olat)
            write(fprintf(fmt, olng, olat) if transform
                  else fprintf(fmt, ilng, ilat, olng, olat))


__all__ = ["decwcs", "listran", "copytran", "grid", "Sky"]
