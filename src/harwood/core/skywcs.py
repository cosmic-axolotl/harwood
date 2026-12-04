"""IRAF's sky coordinate library, pkg/xtools/skywcs: a celestial coordinate
system read from an image's WCS or from a string ("J2000", "galactic", "fk4
B1950 1987.3", "apparent 1992.5"), the transformation of a position between
two such systems through SLALIB, and the summary of a system IRAF writes at the
top of its coordinate files.

From iraf-community 2.18 (skdecode.x, sktransform.x, skwrite.x, skwrdstr.x,
sksaveim.x). As IRAF:

- an image's system comes from the axtype attributes of its WCS (ra/dec,
  glon/glat, elon/elat, slon/slat), its equinox from EQUINOX or else EPOCH,
  RADECSYS when there is one (FK4 before 1984, FK5 after, otherwise), the epoch
  from MJD-WCS, MJD-OBS or DATE-OBS -- RADESYS is not read;
- FK4 positions go through FK5 B1950 with the E-terms removed and added back,
  galactic and supergalactic ones through FK5 J2000, apparent ones through
  slAMP/slMAP at the epoch;
- the summary's epochs print INDEF where the system has none.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import iraffmt
from . import slalib as sl
from .apphot_text import fprintf
from .mwctran import degtorad, radtodeg

INDEFD = 1.6e308
OK, ERR = 0, -1

FTYPE_LIST = ["fk4", "noefk4", "fk5", "icrs", "apparent", "ecliptic", "galactic",
              "supergalactic"]
FK4, FK4NOE, FK5, ICRS, GAPPT = 1, 2, 3, 4, 5
EQTYPE_LIST = ["fk4", "fk4-no-e", "fk5", "icrs", "gappt"]
EQUATORIAL, ECLIPTIC, GALACTIC, SUPERGALACTIC = 1, 2, 3, 4
DEGREES, RADIANS, HOURS = 1, 2, 3
WTYPE_LIST = ["lin", "azp", "tan", "sin", "stg", "arc", "zpn", "zea", "air", "cyp", "car",
              "mer", "cea", "cop", "cod", "coe", "coo", "bon", "pco", "gls", "par", "ait",
              "mol", "csc", "qsc", "tsc", "tnx", "zpx", "tpv"]
WTYPE_LIN = 1
AXTYPE_LIST = ["ra", "dec", "glon", "glat", "elon", "elat", "slon", "slat"]
PIXTYPE_LIST = ["logical", "tv", "physical", "world"]
PIXTYPE_LOGICAL, PIXTYPE_WORLD = 1, 4


def strdic(word: str, words) -> int:
    """IRAF's strdic: an exact match where it is met, else a unique
    abbreviation; 0 otherwise."""
    word = word.strip()
    match = 0
    for entry, name in enumerate(words, start=1):
        if word and name.startswith(word):
            if len(name) == len(word):
                return entry
            if match:
                return 0
            match = entry
    return match


def wrdstr(index: int, words) -> str:
    """sk_wrdstr: the index-th word; an index below 1 gives the first, one past
    the end none."""
    if index <= 1:
        return words[0] if words else ""
    return words[index - 1] if index <= len(words) else ""


def isindef(x: float | None) -> bool:
    return x is None or x >= INDEFD


@dataclass
class Coo:
    """The SKY_* structure."""

    coosystem: str = ""
    ctype: int = 0
    radecsys: int = 0
    equinox: float = INDEFD
    epoch: float = INDEFD
    wtype: int = 0
    plngax: int = 1
    platax: int = 2
    xlax: int = 1
    ylax: int = 2
    pixtype: int = PIXTYPE_WORLD
    nlngax: int = 2048
    nlatax: int = 2048
    nlngunits: int = DEGREES
    nlatunits: int = DEGREES
    vxoff: float = 0.0
    vyoff: float = 0.0
    vxstep: float = 1.0
    vystep: float = 1.0
    status: int = OK


def _ctod(word: str, ip: int):
    """ctod from ip (1-based): the value of the longest number there, or None."""
    text = word[ip - 1:]
    for end in range(len(text), 0, -1):
        v = iraffmt.ctod(text[:end])
        if v is not None:
            return v
    return None


def _letter(word: str) -> str:
    return word[:1]


def _epoch_b(word: str, equinox: float) -> float:
    """The epoch word of an FK4 system: B by default, J or a Julian date."""
    ip = 2 if _letter(word) in "JjBb" and word else 1
    epoch = _ctod(word, ip)
    if epoch is None:
        return sl.epb2d(equinox)
    if epoch <= 3000.0 and _letter(word) in "Jj" and word:
        return sl.epj2d(epoch)
    if epoch > 3000.0:
        return epoch - 2400000.5
    return sl.epb2d(epoch)


def _epoch_j(word: str, equinox: float) -> float:
    """The epoch word of an FK5 system: J by default, B or a Julian date."""
    ip = 2 if _letter(word) in "JjBb" and word else 1
    epoch = _ctod(word, ip)
    if epoch is None:
        return sl.epj2d(equinox)
    if epoch <= 3000.0 and _letter(word) in "Bb" and word:
        return sl.epb2d(epoch)
    if epoch > 3000.0:
        return epoch - 2400000.5
    return sl.epj2d(epoch)


def _epoch_any(word: str):
    """An epoch alone (apparent, ecliptic): B before 1984, J after."""
    ip = 2 if _letter(word) in "JjBb" and word else 1
    epoch = _ctod(word, ip)
    if epoch is None:
        return None
    if epoch <= 3000.0:
        if _letter(word) in "Bb" and word:
            return sl.epb2d(epoch)
        if _letter(word) in "Jj" and word:
            return sl.epj2d(epoch)
        return sl.epb2d(epoch) if epoch < 1984.0 else sl.epj2d(epoch)
    return epoch - 2400000.5


def strwcs(instr: str):
    """sk_strwcs: (status, ctype, radecsys, equinox, epoch)."""
    ctype, radecsys, equinox, epoch = 0, 0, INDEFD, INDEFD
    words = instr.split()
    if not words:
        return ERR, ctype, radecsys, equinox, epoch
    nscan = 1
    nitems = 1
    pos = 1
    str1 = words[0]

    def gargwrd():
        nonlocal pos, nscan
        if pos < len(words):
            w = words[pos]
            pos += 1
            nscan += 1
            return w
        pos += 1
        return ""

    sctype = strdic(str1, FTYPE_LIST)
    if sctype <= 0:
        ctype = EQUATORIAL
    else:
        ctype, radecsys = {1: (EQUATORIAL, FK4), 2: (EQUATORIAL, FK4NOE),
                           3: (EQUATORIAL, FK5), 4: (EQUATORIAL, ICRS),
                           5: (EQUATORIAL, GAPPT), 6: (ECLIPTIC, 0),
                           7: (GALACTIC, 0), 8: (SUPERGALACTIC, 0)}[sctype]
        str1 = gargwrd()
        if nscan > nitems:
            nitems += 1

    if ctype == EQUATORIAL:
        if radecsys in (FK4, FK4NOE):
            ip = 2 if str1[:1] in "JjBb" and str1 else 1
            equinox = _ctod(str1, ip)
            if equinox is None:
                equinox = 1950.0
            if str1[:1] in "Jj" and str1:
                equinox = sl.epb(sl.epj2d(equinox))
            str2 = gargwrd()
            epoch = sl.epb2d(equinox) if nscan <= nitems else _epoch_b(str2, equinox)
        elif radecsys in (FK5, ICRS):
            ip = 2 if str1[:1] in "JjBb" and str1 else 1
            equinox = _ctod(str1, ip)
            if equinox is None:
                equinox = 2000.0
            if str1[:1] in "Bb" and str1:
                equinox = sl.epj(sl.epb2d(equinox))
            str2 = gargwrd()
            epoch = sl.epj2d(equinox) if nscan <= nitems else _epoch_j(str2, equinox)
        elif radecsys == GAPPT:
            equinox = 2000.0
            e = _epoch_any(str1)
            epoch = INDEFD if e is None else e
        else:
            if str1[:1] in "Bb" and str1:
                radecsys = FK4
                equinox = _ctod(str1, 2)
                if equinox is None:
                    equinox = 1950.0
                str2 = gargwrd()
                epoch = sl.epb2d(equinox) if nscan <= nitems else _epoch_b(str2, equinox)
            elif str1[:1] in "Jj" and str1:
                radecsys = FK5
                equinox = _ctod(str1, 2)
                if equinox is None:
                    equinox = 2000.0
                str2 = gargwrd()
                epoch = sl.epj2d(equinox) if nscan <= nitems else _epoch_j(str2, equinox)
            else:
                e = _ctod(str1, 1) if str1 else None
                if e is None:
                    ctype, radecsys, equinox, epoch = 0, 0, INDEFD, INDEFD
                elif e < 1984.0:
                    equinox = e
                    radecsys = FK4
                    str2 = gargwrd()
                    epoch = sl.epb2d(equinox) if nscan <= nitems else _epoch_b(str2, equinox)
                else:
                    equinox = e
                    radecsys = FK5
                    str2 = gargwrd()
                    epoch = sl.epj2d(equinox) if nscan <= nitems else _epoch_j(str2, equinox)
    elif ctype == ECLIPTIC:
        e = _epoch_any(str1)
        epoch = INDEFD if e is None else e
    elif ctype in (GALACTIC, SUPERGALACTIC):
        e = _epoch_any(str1)
        if e is None:
            epoch = sl.epb2d(1950.0)
        else:
            epoch = e

    if ctype == 0:
        stat = ERR
    elif ctype == EQUATORIAL and (radecsys == 0 or isindef(equinox) or isindef(epoch)):
        stat = ERR
    elif ctype == ECLIPTIC and isindef(epoch):
        stat = ERR
    else:
        stat = OK
    return stat, ctype, radecsys, equinox, epoch


def decwstr(instr: str, imcoo: Coo | None = None) -> Coo:
    """sk_decwstr."""
    coo = Coo(coosystem=instr)
    if imcoo is not None:
        for f in ("nlngax", "nlatax", "plngax", "platax", "xlax", "ylax", "vxoff", "vyoff",
                  "vxstep", "vystep", "wtype"):
            setattr(coo, f, getattr(imcoo, f))
    coo.pixtype = PIXTYPE_WORLD
    coo.status, coo.ctype, coo.radecsys, coo.equinox, coo.epoch = strwcs(instr)
    if coo.ctype == EQUATORIAL:
        coo.nlngunits, coo.nlatunits = HOURS, DEGREES
    else:
        coo.nlngunits, coo.nlatunits = DEGREES, DEGREES
    return coo


# ----------------------------------------------------------------- images


def _imgetd(header, key: str):
    """imgetd: the card's value read by ctod; None when there is no such card
    or it is not a number."""
    if key not in header:
        return None
    try:
        card = header.cards[key]
    except (KeyError, IndexError):
        return None
    value = card.value
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        v = _ctod(value.strip(), 1) if value.strip() else None
        return v
    try:
        from .imwcs import _value
        return _value(card.image)
    except Exception:  # noqa: BLE001
        return float(value)


def _imgstr(header, key: str):
    if key not in header:
        return None
    value = header[key]
    return value.strip() if isinstance(value, str) else str(value)


def _mjd(header):
    """MJD-WCS, MJD-OBS, or DATE-OBS made an MJD: (found, mjd or None)."""
    from .rvcorrect import dtm_decode

    for key in ("MJD-WCS", "MJD-OBS"):
        v = _imgetd(header, key)
        if v is not None:
            return True, v
    text = _imgstr(header, "DATE-OBS")
    if text is None:
        return False, None
    got = dtm_decode(text)
    if got is None:
        return True, None
    year, month, day, hours = got
    mjd, ier = sl.caldj(year, month, day)
    if ier != 0:
        return True, None
    if hours is not None and 0.0 <= hours <= 24.0:
        mjd = mjd + hours / 24.0
    return True, mjd


def imwcs(header, mw):
    """sk_imwcs: (status, ctype, lngax, latax, wtype, radecsys, equinox,
    epoch), the values set before a failure kept, as IRAF leaves them."""
    ctype = lngax = latax = wtype = radecsys = 0
    equinox = epoch = INDEFD
    sysw = mw.wcs
    for i in range(1, mw.ndim + 1):
        atval = sysw.gwattrs(i, "axtype")
        axtype = strdic(atval if atval is not None else "INDEF", AXTYPE_LIST)
        if axtype in (1, 2):
            ctype = EQUATORIAL
        elif axtype in (5, 6):
            ctype = ECLIPTIC
        elif axtype in (3, 4):
            ctype = GALACTIC
        elif axtype in (7, 8):
            ctype = SUPERGALACTIC
        if axtype in (1, 3, 5, 7):
            lngax = i
        elif axtype in (2, 4, 6, 8):
            latax = i
    if ctype == 0 or lngax == 0 or latax == 0:
        return ERR, ctype, lngax, latax, wtype, radecsys, equinox, epoch
    atval = sysw.gwattrs(lngax, "wtype")
    if atval is None:
        atval = sysw.gwattrs(latax, "wtype")
        if atval is None:
            atval = "linear"
    wtype = strdic(atval, WTYPE_LIST)
    if wtype == 0:
        return ERR, ctype, lngax, latax, wtype, radecsys, equinox, epoch

    if ctype == EQUATORIAL:
        # imgetd fails on a missing card and on one that is not a number
        eq = _imgetd(header, "EQUINOX")
        if eq is None:
            eq = _imgetd(header, "EPOCH")
        equinox = INDEFD if eq is None else eq
        text = _imgstr(header, "RADECSYS")
        radecsys = 0 if text is None else strdic(text.lower(), EQTYPE_LIST)
        if radecsys == 0:
            if isindef(equinox):
                radecsys = FK5
            elif equinox < 1984.0:
                radecsys = FK4
            else:
                radecsys = FK5
        _found, mjd = _mjd(header)
        epoch = INDEFD if mjd is None else mjd
        if radecsys in (FK4, FK4NOE):
            if isindef(equinox):
                equinox = 1950.0
            if isindef(epoch):
                epoch = sl.epb2d(1950.0)
        elif radecsys in (FK5, ICRS):
            if isindef(equinox):
                equinox = 2000.0
            if isindef(epoch):
                epoch = sl.epj2d(2000.0)
        elif radecsys == GAPPT:
            equinox = 2000.0
        if isindef(epoch):
            return ERR, ctype, lngax, latax, wtype, radecsys, equinox, epoch

    if ctype == ECLIPTIC:
        _found, mjd = _mjd(header)
        epoch = INDEFD if mjd is None else mjd
        if isindef(epoch):
            return ERR, ctype, lngax, latax, wtype, radecsys, equinox, epoch

    if ctype in (GALACTIC, SUPERGALACTIC):
        found, mjd = _mjd(header)
        epoch = sl.epb2d(1950.0) if mjd is None else mjd

    return OK, ctype, lngax, latax, wtype, radecsys, equinox, epoch


def decim(name: str, header, wcs: str, shape):
    """sk_decim: (status, mw or None, coo). shape is IM_LEN."""
    from . import imwcs as W

    coo = Coo(coosystem=f"{name} {wcs}")
    try:
        mw = W.loadim(header)
    except W.MwcsError:
        coo.ctype = coo.radecsys = 0
        coo.equinox = coo.epoch = INDEFD
        coo.pixtype = PIXTYPE_LOGICAL
        coo.status = ERR
        return ERR, None, coo
    coo.pixtype = strdic(wcs, PIXTYPE_LIST)
    if coo.pixtype <= 0:
        coo.pixtype = PIXTYPE_LOGICAL
    (stat, coo.ctype, coo.plngax, coo.platax, coo.wtype, coo.radecsys, coo.equinox,
     coo.epoch) = imwcs(header, mw)
    if stat == OK:
        if coo.ctype == EQUATORIAL:
            coo.nlngunits, coo.nlatunits = HOURS, DEGREES
        laxno = list(range(1, mw.ndim + 1))
        if mw.axmap:
            laxno = [a for a, _v in mw.axmap]
        lx = laxno[coo.plngax - 1]
        ly = laxno[coo.platax - 1]
        coo.xlax, coo.ylax = (lx, ly) if lx < ly else (ly, lx)
        if coo.xlax <= 0 or coo.ylax <= 0:
            stat = ERR
        else:
            coo.vxoff = coo.vyoff = 0.0
            coo.vxstep = coo.vystep = 1.0
            coo.nlngax = shape[coo.xlax - 1] if coo.xlax <= len(shape) else 1
            coo.nlatax = shape[coo.ylax - 1] if coo.ylax <= len(shape) else 1
    else:
        mw = None
        coo.xlax, coo.ylax = 1, 2
        coo.nlngax = coo.nlatax = 2048
    coo.status = stat
    return stat, mw, coo


# ----------------------------------------------------------------- transformations


def _fk4_to_fk5(cin: Coo, cout: Coo, ilng, ilat, pmflag, pmlng, pmlat, px, rv):
    """The FK4 input steps common to sk_lltran and sk_equatorial."""
    if pmflag:
        olng, olat = sl.pm(ilng, ilat, pmlng, pmlat, px, rv, sl.epb(cin.epoch),
                           sl.epb(cout.epoch))
    else:
        olng, olat = ilng, ilat
    if cin.radecsys == FK4:
        olng, olat = sl.subet(olng, olat, cin.equinox)
    if cin.equinox != 1950.0:
        olng, olat = sl.prcs(1, cin.equinox, 1950.0, olng, olat)
    olng, olat = sl.addet(olng, olat, 1950.0)
    olng, olat = sl.fk45z(olng, olat, sl.epb(cout.epoch if pmflag else cin.epoch))
    return olng, olat


def _from_fk5_j2000(cout: Coo, olng, olat, px):
    """FK5 J2000 to an equatorial output system (the galactic, ecliptic and
    supergalactic branches of sk_lltran)."""
    rs = cout.radecsys
    if rs in (FK4, FK4NOE):
        olng, olat, _a, _b = sl.fk54z(olng, olat, sl.epb(cout.epoch))
        olng, olat = sl.subet(olng, olat, 1950.0)
        if cout.equinox != 1950.0:
            olng, olat = sl.prcs(1, 1950.0, cout.equinox, olng, olat)
        if rs == FK4:
            olng, olat = sl.addet(olng, olat, cout.equinox)
    elif rs == FK5:
        if cout.equinox != 2000.0:
            olng, olat = sl.prcs(2, 2000.0, cout.equinox, olng, olat)
    elif rs == ICRS:
        olng, olat = sl.fk5hz(olng, olat, 2000.0)
        if cout.equinox != 2000.0:
            olng, olat = sl.prcs(2, 2000.0, cout.equinox, olng, olat)
    elif rs == GAPPT:
        olng, olat = sl.map_(olng, olat, 0.0, 0.0, px, 0.0, 2000.0, cout.epoch)
    return olng, olat


def lltran(cin: Coo, cout: Coo, ilng: float, ilat: float, pmlng=None, pmlat=None,
           px: float = 0.0, rv: float = 0.0):
    """sk_lltran, radians in and out."""
    if cin.ctype == cout.ctype:
        if cin.ctype == EQUATORIAL:
            return equatorial(cin, cout, ilng, ilat, pmlng, pmlat, px, rv)
        if cin.ctype == ECLIPTIC:
            if cin.epoch == cout.epoch:
                return ilng, ilat
            olng, olat = sl.ecleq(ilng, ilat, cin.epoch)
            return sl.eqecl(olng, olat, cout.epoch)
        return ilng, ilat
    pmflag = pmlng is not None and pmlat is not None
    olng, olat = ilng, ilat
    if cin.ctype == EQUATORIAL:
        rs = cin.radecsys
        if rs in (FK4, FK4NOE):
            olng, olat = _fk4_to_fk5(cin, cout, ilng, ilat, pmflag, pmlng, pmlat, px, rv)
        elif rs in (FK5, ICRS):
            if pmflag:
                olng, olat = sl.pm(ilng, ilat, pmlng, pmlat, px, rv, sl.epj(cin.epoch),
                                   sl.epj(cout.epoch))
            if cin.equinox != 2000.0:
                olng, olat = sl.prcs(2, cin.equinox, 2000.0, olng, olat)
            if rs == ICRS:
                olng, olat, _a, _b = sl.hfk5z(olng, olat, 2000.0)
        elif rs == GAPPT:
            olng, olat = sl.amp(ilng, ilat, cin.epoch, 2000.0)
        if cout.ctype == ECLIPTIC:
            olng, olat = sl.eqecl(olng, olat, cout.epoch)
        elif cout.ctype == GALACTIC:
            olng, olat = sl.eqgal(olng, olat)
        elif cout.ctype == SUPERGALACTIC:
            olng, olat = sl.eqgal(olng, olat)
            olng, olat = sl.galsup(olng, olat)
        else:
            olng, olat = ilng, ilat
    elif cin.ctype == ECLIPTIC:
        olng, olat = sl.ecleq(ilng, ilat, cin.epoch)
        if cout.ctype == EQUATORIAL:
            olng, olat = _from_fk5_j2000(cout, olng, olat, px)
        elif cout.ctype == GALACTIC:
            olng, olat = sl.eqgal(olng, olat)
        elif cout.ctype == SUPERGALACTIC:
            olng, olat = sl.eqgal(olng, olat)
            olng, olat = sl.galsup(olng, olat)
        else:
            olng, olat = ilng, ilat
    elif cin.ctype == GALACTIC:
        if cout.ctype == EQUATORIAL:
            olng, olat = sl.galeq(ilng, ilat)
            olng, olat = _from_fk5_j2000(cout, olng, olat, px)
        elif cout.ctype == ECLIPTIC:
            olng, olat = sl.galeq(ilng, ilat)
            olng, olat = sl.eqecl(olng, olat, cout.epoch)
        elif cout.ctype == SUPERGALACTIC:
            olng, olat = sl.galsup(ilng, ilat)
        else:
            olng, olat = ilng, ilat
    elif cin.ctype == SUPERGALACTIC:
        if cout.ctype == EQUATORIAL:
            olng, olat = sl.supgal(ilng, ilat)
            olng, olat = sl.galeq(olng, olat)
            olng, olat = _from_fk5_j2000(cout, olng, olat, px)
        elif cout.ctype == ECLIPTIC:
            olng, olat = sl.supgal(ilng, ilat)
            olng, olat = sl.galeq(olng, olat)
            olng, olat = sl.eqecl(olng, olat, cout.epoch)
        elif cout.ctype == GALACTIC:
            olng, olat = sl.supgal(ilng, ilat)
        else:
            olng, olat = ilng, ilat
    return olng, olat


def equatorial(cin: Coo, cout: Coo, ilng, ilat, pmlng=None, pmlat=None, px=0.0, rv=0.0):
    """sk_equatorial."""
    if (cin.radecsys == cout.radecsys and cin.equinox == cout.equinox
            and cin.epoch == cout.epoch):
        return ilng, ilat
    pmflag = pmlng is not None and pmlat is not None
    olng, olat = ilng, ilat
    rin, rout = cin.radecsys, cout.radecsys
    if rin in (FK4, FK4NOE):
        olng, olat = _fk4_to_fk5(cin, cout, ilng, ilat, pmflag, pmlng, pmlat, px, rv)
        if rout in (FK4, FK4NOE):
            olng, olat, _a, _b = sl.fk54z(olng, olat, sl.epb(cout.epoch))
            olng, olat = sl.subet(olng, olat, 1950.0)
            if cout.equinox != 1950.0:
                olng, olat = sl.prcs(1, 1950.0, cout.equinox, olng, olat)
            if rout == FK4:
                olng, olat = sl.addet(olng, olat, cout.equinox)
        elif rout == FK5:
            if cout.equinox != 2000.0:
                olng, olat = sl.prcs(2, 2000.0, cout.equinox, olng, olat)
        elif rout == ICRS:
            olng, olat = sl.fk5hz(olng, olat, 2000.0)
            if cout.equinox != 2000.0:
                olng, olat = sl.prcs(2, 2000.0, cout.equinox, olng, olat)
        elif rout == GAPPT:
            olng, olat = sl.map_(olng, olat, 0.0, 0.0, px, 0.0, 2000.0, cout.epoch)
    elif rin in (FK5, GAPPT):
        if rin == FK5:
            if pmflag:
                olng, olat = sl.pm(ilng, ilat, pmlng, pmlat, px, rv, sl.epj(cin.epoch),
                                   sl.epj(cout.epoch))
        else:
            olng, olat = sl.amp(ilng, ilat, cin.epoch, 2000.0)
        if rout in (FK4, FK4NOE):
            if cin.equinox != 2000.0:
                olng, olat = sl.prcs(2, cin.equinox, 2000.0, olng, olat)
            olng, olat, _a, _b = sl.fk54z(olng, olat, sl.epb(cout.epoch))
            olng, olat = sl.subet(olng, olat, 1950.0)
            if cout.equinox != 1950.0:
                olng, olat = sl.prcs(1, 1950.0, cout.equinox, olng, olat)
            if rout == FK4:
                olng, olat = sl.addet(olng, olat, cout.equinox)
        elif rout == FK5:
            if cin.equinox != cout.equinox:
                olng, olat = sl.prcs(2, cin.equinox, cout.equinox, olng, olat)
        elif rout == ICRS:
            if cin.equinox != 2000.0:
                olng, olat = sl.prcs(2, cin.equinox, 2000.0, olng, olat)
            olng, olat = sl.fk5hz(olng, olat, sl.epj(cin.epoch))
            if cout.equinox != 2000.0:
                olng, olat = sl.prcs(2, 2000.0, cout.equinox, olng, olat)
        elif rout == GAPPT:
            if cin.equinox != 2000.0:
                olng, olat = sl.prcs(2, cin.equinox, 2000.0, olng, olat)
            olng, olat = sl.map_(olng, olat, 0.0, 0.0, px, 0.0, 2000.0, cout.epoch)
    elif rin == ICRS:
        if pmflag:
            olng, olat = sl.pm(ilng, ilat, pmlng, pmlat, px, rv, sl.epj(cin.epoch),
                               sl.epj(cout.epoch))
        if rout in (FK4, FK4NOE):
            if cin.equinox != 2000.0:
                olng, olat = sl.prcs(2, cin.equinox, 2000.0, olng, olat)
            olng, olat, _a, _b = sl.hfk5z(olng, olat, 2000.0)
            olng, olat, _a, _b = sl.fk54z(olng, olat, sl.epb(cout.epoch))
            olng, olat = sl.subet(olng, olat, 1950.0)
            if cout.equinox != 1950.0:
                olng, olat = sl.prcs(1, 1950.0, cout.equinox, olng, olat)
            if rout == FK4:
                olng, olat = sl.addet(olng, olat, cout.equinox)
        elif rout == FK5:
            if cin.equinox != 2000.0:
                olng, olat = sl.prcs(2, cin.equinox, 2000.0, olng, olat)
            olng, olat, _a, _b = sl.hfk5z(olng, olat, sl.epj(cout.epoch))
            if cout.equinox != 2000.0:
                olng, olat = sl.prcs(2, 2000.0, cout.equinox, olng, olat)
        elif rout == ICRS:
            if cin.equinox != cout.equinox:
                olng, olat = sl.prcs(2, cin.equinox, cout.equinox, olng, olat)
        elif rout == GAPPT:
            if cin.equinox != 2000.0:
                olng, olat = sl.prcs(2, cin.equinox, 2000.0, olng, olat)
            olng, olat, _a, _b = sl.hfk5z(olng, olat, sl.epj(cout.epoch))
            olng, olat = sl.map_(olng, olat, 0.0, 0.0, px, 0.0, 2000.0, cout.epoch)
    return olng, olat


def ultran(cin: Coo, cout: Coo, lngs, lats):
    """sk_ultran: the native units of each system (hours or degrees) in and out."""
    olngs, olats = [], []
    for lng, lat in zip(lngs, lats, strict=True):
        tlng = (degtorad(15.0 * lng) if cin.nlngunits == HOURS else
                degtorad(lng) if cin.nlngunits == DEGREES else lng)
        tlat = (degtorad(15.0 * lat) if cin.nlatunits == HOURS else
                degtorad(lat) if cin.nlatunits == DEGREES else lat)
        olng, olat = lltran(cin, cout, tlng, tlat, None, None, 0.0, 0.0)
        olngs.append(radtodeg(olng) / 15.0 if cout.nlngunits == HOURS else
                     radtodeg(olng) if cout.nlngunits == DEGREES else olng)
        olats.append(radtodeg(olat) / 15.0 if cout.nlatunits == HOURS else
                     radtodeg(olat) if cout.nlatunits == DEGREES else olat)
    return olngs, olats


def lltransform(cref: Coo, cin: Coo, rxlng, rylat):
    """rg_lltransform (pkg/images/lib/rglltran.x): degrees, in the reference's
    axis order in and out."""
    xs, ys = [], []
    swap = not cref.plngax < cref.platax
    for x, y in zip(rxlng, rylat, strict=True):
        if not swap:
            olng, olat = lltran(cref, cin, degtorad(x), degtorad(y))
            xs.append(radtodeg(olng))
            ys.append(radtodeg(olat))
        else:
            olng, olat = lltran(cref, cin, degtorad(y), degtorad(x))
            xs.append(radtodeg(olat))
            ys.append(radtodeg(olng))
    return xs, ys


# ----------------------------------------------------------------- summaries


def _d(x: float):
    return None if isindef(x) else x


def _epj(x):
    return None if isindef(x) else sl.epj(x)


def _epb(x):
    return None if isindef(x) else sl.epb(x)


def inwrite(label: str, system: str, coo: Coo, comment: bool = True) -> str:
    """sk_inwrite (comment) or sk_inprint."""
    c = "# " if comment else ""
    i = "#     " if comment else "    "
    out = ""
    epoch = coo.epoch
    if coo.ctype == EQUATORIAL:
        rd = wrdstr(coo.radecsys, EQTYPE_LIST) or "FK5"
        out += f"{c}{label}: {system}  Coordinates: equatorial {rd.upper()}\n"
        if coo.radecsys == GAPPT:
            out += fprintf(f"{i}MJD: %0.5f Epoch: J%0.8f B%0.8f\n", _d(epoch), _epj(epoch),
                           _epb(epoch))
        elif coo.radecsys in (FK5, ICRS):
            out += fprintf(f"{i}Equinox: J%0.3f Epoch: J%0.8f MJD: %0.5f\n",
                           _d(coo.equinox), _epj(epoch), _d(epoch))
        else:
            out += fprintf(f"{i}Equinox: B%0.3f Epoch: B%0.8f MJD: %0.5f\n",
                           _d(coo.equinox), _epb(epoch), _d(epoch))
    elif coo.ctype in (ECLIPTIC, GALACTIC, SUPERGALACTIC):
        name = {ECLIPTIC: "ecliptic", GALACTIC: "galactic",
                SUPERGALACTIC: "supergalactic"}[coo.ctype]
        out += f"{c}{label}: {system}  Coordinates: {name}\n"
        out += fprintf(f"{i}MJD: %0.5f Epoch: J%0.8f B%0.8f\n", _d(epoch), _epj(epoch),
                       _epb(epoch))
    return out


def imwrite(label: str, imagesys: str, coo: Coo, comment: bool = True) -> str:
    """sk_imwrite (comment) or sk_imprint, with their differences."""
    c = "# " if comment else ""
    i = "#     " if comment else "    "
    words = imagesys.split()
    imname = words[0] if words else ""
    proj = wrdstr(coo.wtype, WTYPE_LIST) or "linear"
    wcsstr = wrdstr(coo.pixtype, PIXTYPE_LIST) or "world"
    epoch = coo.epoch
    out = ""
    axes = {EQUATORIAL: "Ra/Dec", ECLIPTIC: "Elong/Elat", GALACTIC: "Glong/Glat",
            SUPERGALACTIC: "Slong/Slat"}.get(coo.ctype)
    if axes is None:
        return out
    out += (f"{c}{label}: {imname} {wcsstr.lower()}  Projection: {proj.upper()}  "
            f"{axes} axes: {coo.plngax}/{coo.platax}\n")
    if coo.ctype == EQUATORIAL:
        rd = (wrdstr(coo.radecsys, EQTYPE_LIST) or "FK5").upper()
        if coo.radecsys == GAPPT:
            out += f"{i}Coordinates: equatorial {rd}\n"
            out += fprintf(f"{i}MJD: %0.5f Epoch: J%0.8f B%0.8f\n", _d(epoch), _epj(epoch),
                           _epb(epoch))
        elif coo.radecsys in (FK5, ICRS):
            out += fprintf(f"{i}Coordinates: equatorial {rd} Equinox: J%0.3f\n",
                           _d(coo.equinox))
            out += fprintf(f"{i}Epoch: J%0.8f MJD: %0.5f\n", _epj(epoch), _d(epoch))
        else:
            out += fprintf(f"{i}Coordinates: equatorial {rd} Equinox: B%0.3f\n",
                           _d(coo.equinox))
            out += fprintf(f"{i}Epoch: B%0.8f MJD: %0.5f\n", _epb(epoch), _d(epoch))
    else:
        name = {ECLIPTIC: "ecliptic", GALACTIC: "galactic",
                SUPERGALACTIC: "supergalactic"}[coo.ctype]
        out += f"{i}Coordinates: {name}\n"
        # the written ecliptic and the printed galactic lines have two blanks
        two = (coo.ctype == ECLIPTIC) == comment
        sep = "  " if (two and coo.ctype in (ECLIPTIC, GALACTIC)) else " "
        out += fprintf(f"{i}MJD: %0.5f{sep}Epoch: J%0.8f B%0.8f\n", _d(epoch),
                       _epj(epoch), _epb(epoch))
    return out


def iiwrite(label: str, imagesys: str, mw, coo: Coo, comment: bool = True) -> str:
    """sk_iiwrite / sk_iiprint."""
    if mw is None:
        return inwrite(label, imagesys, coo, comment)
    return imwrite(label, imagesys, coo, comment)


def enwcs(coo: Coo) -> str:
    """sk_enwcs."""
    if coo.ctype == EQUATORIAL:
        rs = coo.radecsys
        if rs == GAPPT:
            if isindef(coo.epoch):
                return "apparent"
            return fprintf("apparent J%0.8f", sl.epj(coo.epoch))
        if rs == FK5:
            return fprintf("fk5 J%0.3f J%0.8f", coo.equinox, sl.epj(coo.epoch))
        if rs == ICRS:
            return fprintf("icrs J%0.3f J%0.8f", coo.equinox, sl.epj(coo.epoch))
        if rs == FK4:
            return fprintf("fk4 B%0.3f B%0.8f", coo.equinox, sl.epb(coo.epoch))
        if rs == FK4NOE:
            return fprintf("fk4noe B%0.3f B%0.8f", coo.equinox, sl.epb(coo.epoch))
        return ""
    if coo.ctype == ECLIPTIC:
        if isindef(coo.epoch):
            return "ecliptic"
        return fprintf("ecliptic J%0.8f", sl.epj(coo.epoch))
    if coo.ctype == GALACTIC:
        return fprintf("galactic J%0.8f", sl.epj(coo.epoch))
    if coo.ctype == SUPERGALACTIC:
        return fprintf("supergalactic j%0.8f", sl.epj(coo.epoch))
    return ""
