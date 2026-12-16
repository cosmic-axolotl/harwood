"""IRAF's image WCS as MWCS keeps it: read from the header card by card
(mw_loadim, iw_rfits, iw_enterwcs) and written back (mw_saveim).

What the round trip does that a plain copy of keywords does not:

- the cards IRAF knows (WCSDIM, CTYPEn, CRVALn, CRPIXn, CDELTn, CROTA2,
  CDi_j, LTVn, LTMi_j, WATn_nnn, WAXMAPnn, WSVn_LEN, WSVn_nnn) are found in
  the target header first; a card whose value is unchanged keeps its text, a
  changed one is rewritten where it stands, a new one goes at the end, and
  every one of them that the new WCS does not write is deleted;
- a value of zero is never written (no CRVAL2 = 0, no CD1_2 = 0);
- CDELT/CROTA2 become a CD matrix; CDELT is written as well only when that
  matrix is diagonal;
- a linear axis's CTYPE is its label when the label fits in eight characters,
  LINEAR otherwise; a celestial one is rebuilt from axtype and the function
  (RA---TAN, DEC--TAN, GLON-...);
- the attributes go to WAT cards in the order they were set: system first,
  then wtype and axtype from the projection, then what the WAT cards said.

Cards other than these (PCi_j, RADESYS, EQUINOX...) are left alone.

Translated from IRAF, sys/mwcs, Copyright (c) 1986 Association of Universities
for Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import iraffmt
from .geomap import fp_equald

MAX_FITSCOLS = 68
IDB_STARTVALUE = 10
NDIGITS_DP = iraffmt.NDIGITS_DP
RADIAN = float(np.float32(57.295779513082320877))

(TY_CTYPE, TY_CDELT, TY_CROTA, TY_CRPIX, TY_CRVAL, TY_CD, TY_LTV, TY_LTM, TY_WATDATA,
 TY_WAXMAP, TY_WCSDIM, TY_WSVLEN, TY_WSVDATA) = range(1, 14)
ERR = -1

# wfinit.x: every function but sampled needs RA and DEC
FUNCTIONS = {"sampled": False, "tan": True, "arc": True, "gls": True, "sin": True,
             "multispec": True, "ait": True, "car": True, "csc": True, "mer": True,
             "mol": True, "par": True, "pco": True, "qsc": True, "stg": True, "tsc": True,
             "zea": True, "zpx": True, "zpn": True, "tnx": True, "tpv": True}


class MwcsError(ValueError):
    """What mw_openim stops on."""


def _digit(ch: str) -> int:
    return ord(ch) - ord("0")


def _ctoi(text: str, ip: int):
    """ctoi from 0-based ip: (value, new ip) or (None, ip)."""
    j = ip
    while j < len(text) and text[j] in " \t":
        j += 1
    k = j
    while k < len(text) and text[k].isdigit():
        k += 1
    if k == j:
        return None, ip
    return int(text[j:k]), k


def cardtype(card: str):
    """iw_cardtype: (type, axis, index), or None for a card MWCS ignores."""
    c = card.ljust(80)
    ch1, ch2 = c[0], c[1]
    if ch1 == "C":
        if ch2 == "D":
            if c[2].isdigit():
                return (TY_CD, _digit(c[4]), _digit(c[2])) if c[5] == " " else None
            if c.startswith("CDELT"):
                return (TY_CDELT, _digit(c[5]), ERR) if c[6] == " " else None
        elif ch2 == "R":
            if c.startswith("CROTA2"):
                return TY_CROTA, ERR, ERR
            if c.startswith("CRPIX"):
                return (TY_CRPIX, _digit(c[5]), ERR) if c[6] == " " else None
            if c.startswith("CRVAL"):
                return (TY_CRVAL, _digit(c[5]), ERR) if c[6] == " " else None
        elif ch2 == "T" and c.startswith("CTYPE"):
            return (TY_CTYPE, _digit(c[5]), ERR) if c[6] == " " else None
    elif ch1 == "L" and ch2 == "T":
        if c[2] == "V" and c[3].isdigit():
            return TY_LTV, _digit(c[3]), ERR
        if c[2] == "M" and c[3].isdigit():
            return TY_LTM, _digit(c[3]), _digit(c[5])
    elif ch1 == "W":
        if ch2 == "A":
            if c[2] == "T" and c[3].isdigit():
                index, _ = _ctoi(c, 4 if c[4].isdigit() else 5)
                return (TY_WATDATA, _digit(c[3]), index) if index is not None else None
            if c.startswith("WAXMAP"):
                index, _ = _ctoi(c, 6)
                return (TY_WAXMAP, ERR, index) if index is not None else None
        elif ch2 == "C" and c.startswith("WCSDIM"):
            return TY_WCSDIM, ERR, ERR
        elif ch2 == "S" and c[2] == "V" and c[3].isdigit():
            if c[4:8] == "_LEN":
                return TY_WSVLEN, _digit(c[3]), ERR
            index, _ = _ctoi(c, 4 if c[4].isdigit() else 5)
            if index is not None:
                return TY_WSVDATA, _digit(c[3]), index
    return None


def _value(image: str) -> float:
    """ctod on a card's value field; 0 when it is not a number."""
    text = image[IDB_STARTVALUE:]
    j = 0
    while j < len(text) and text[j] in " \t":
        j += 1
    k = j
    while k < len(text) and text[k] not in " \t/":
        k += 1
    for end in range(k, j, -1):
        v = iraffmt.ctod(text[j:end])
        if v is not None:
            return v
    return 0.0


@dataclass
class Card:
    type: int
    axis: int
    index: int
    image: str
    updated: bool = False

    @property
    def keyword(self) -> str:
        return self.image[:8].replace(" ", "")


@dataclass
class IW:
    """iw_rfits: the WCS cards of a header and what they say."""

    ndim: int
    cards: list = field(default_factory=list)
    ctype: dict = field(default_factory=dict)
    cdelt: dict = field(default_factory=dict)
    crota: float = 0.0
    crpix: dict = field(default_factory=dict)
    crval: dict = field(default_factory=dict)
    cd: dict = field(default_factory=dict)      # (axis, index): CD<index>_<axis>
    ltv: dict = field(default_factory=dict)
    ltm: dict = field(default_factory=dict)     # (axis, index): LTM<axis>_<index>
    wsvlen: dict = field(default_factory=dict)

    def find(self, type_, axis=ERR, index=0):
        for c in self.cards:
            if c.type != type_:
                continue
            if axis >= 0 and c.axis != axis:
                continue
            if index > 0 and c.index != index:
                continue
            return c
        return None

    def big(self, type_, axis) -> str:
        """iw_gbigfits: the cards of a long string joined; one blank after each
        closing quote."""
        n = sum(1 for c in self.cards if c.axis == axis and c.type == type_)
        out = []
        for j in range(1, n + 1):
            card = next((c for c in self.cards
                         if c.axis == axis and c.index == j and c.type == type_), None)
            if card is None:
                continue
            img = card.image.ljust(80)
            for i in range(1, MAX_FITSCOLS + 1):
                ip = IDB_STARTVALUE + i
                ch = img[ip] if ip < len(img) else ""
                if ch in ("", "\n"):
                    break
                if ch == "'":
                    nxt = img[ip + 1] if ip + 1 < len(img) else ""
                    if nxt == "'":
                        out.append(ch)
                    elif img[ip - 1] == "'":
                        pass
                    elif i > 1:
                        out.append(" ")
                        break
                    else:
                        break
                else:
                    out.append(ch)
        return "".join(out)


def rfits(header, naxis: int | None = None) -> IW:
    ndim = int(header.get("NAXIS", 0)) if naxis is None else naxis
    iw = IW(ndim=0)
    seen = set()
    wcsdim = None
    for card in header.cards:
        image = card.image
        t = cardtype(image)
        if t is None:
            continue
        type_, axis, index = t
        if t in seen:
            continue
        seen.add(t)
        c = Card(type_, axis, index, image)
        iw.cards.append(c)
        ndim = max(ndim, axis)
        if type_ == TY_CTYPE:
            text = image[IDB_STARTVALUE:]
            iw.ctype[axis] = text.lstrip(" '")
        elif type_ == TY_CDELT:
            iw.cdelt[axis] = _value(image)
        elif type_ == TY_CROTA:
            iw.crota = float(np.float32(_value(image)))    # a real in the IMWCS struct
        elif type_ == TY_CRPIX:
            iw.crpix[axis] = _value(image)
        elif type_ == TY_CRVAL:
            iw.crval[axis] = _value(image)
        elif type_ == TY_CD:
            iw.cd[(axis, index)] = _value(image)
        elif type_ == TY_LTV:
            iw.ltv[axis] = _value(image)
        elif type_ == TY_LTM:
            iw.ltm[(axis, index)] = _value(image)
        elif type_ == TY_WSVLEN:
            iw.wsvlen[axis] = int(_value(image))
        elif type_ == TY_WCSDIM:
            v, _ = _ctoi(image, IDB_STARTVALUE)
            if v is not None:
                wcsdim = v
    iw.ndim = wcsdim if wcsdim else ndim
    return iw


# ------------------------------------------------------------------ MWCS


def refstr(sbuf: list | None, text: str) -> str:
    """mw_refstr: the first string of the MWCS's buffer that starts with
    text -- IRAF compares only text's own characters, so 'Wave' finds
    'Wavelength' and '' the first string of all -- or text, added."""
    if sbuf is None:
        return text
    for held in sbuf:
        if held.startswith(text):
            return held
    sbuf.append(text)
    return text


@dataclass
class System:
    name: str
    ndim: int
    attrs: list = field(default_factory=list)   # [axis, name, value], in order
    axclass: dict = field(default_factory=dict)  # axis -> function index (0 linear)
    funcs: list = field(default_factory=list)    # [(name, axes)]
    r: np.ndarray | None = None
    w: np.ndarray | None = None
    cd: np.ndarray | None = None                 # row form: cd[j, i] = CD<j+1>_<i+1>
    samples: dict = field(default_factory=dict)  # axis -> (pv, wv)
    sbuf: list | None = None                     # the MWCS's strings, shared

    def refstr(self, text: str) -> str:
        return refstr(self.sbuf, text)

    def swattrs(self, axis, name, value):
        """mw_swattrs: the value (and a new attribute's name) through
        mw_refstr, so a string the buffer already holds a longer form of
        comes back as that."""
        for a in self.attrs:
            if a[0] == axis and a[1] == name:
                a[2] = self.refstr(value)
                return
        name = self.refstr(name)
        self.attrs.append([axis, name, self.refstr(value)])

    def gwattrs(self, axis, name):
        for a in self.attrs:
            if a[0] == axis and a[1] == name:
                return a[2]
        return None

    def swtype(self, axes, wtype, wattr=""):
        """mw_swtype."""
        if wtype:
            if wtype != "linear" and wtype not in FUNCTIONS:
                raise MwcsError(f"Unknown function ({wtype})")
            if wtype != "linear":
                self.funcs.append((wtype, list(axes)))
                fno = len(self.funcs)
            else:
                fno = 0
            for a in axes:
                self.swattrs(a, "wtype", wtype)
                self.axclass[a] = fno
        ax = axes[0]
        s, ip = wattr, 0
        while ip < len(s):
            while ip < len(s) and s[ip] in " \t,\n:":
                ip += 1
            if ip >= len(s):
                break
            j = ip
            while ip < len(s) and (s[ip].isalnum() or s[ip] in "_$"):
                ip += 1
            name = s[j:ip]
            if name == "axis":
                i, k = _ctoi(s, ip)
                if i is not None:
                    ax = axes[i - 1]
                    ip = k
                    continue
            while ip < len(s) and s[ip] in " \t=\n":
                ip += 1
            value, ip = _ctowrd(s, ip)
            self.swattrs(ax, name, value)
            if ip == j:          # nothing consumed: avoid a loop on junk
                ip += 1


def _ctowrd(s: str, ip: int):
    while ip < len(s) and s[ip] in " \t":
        ip += 1
    out = []
    if ip < len(s) and s[ip] in "\"'":
        delim = s[ip]
        ip += 1
        while ip < len(s):
            ch = s[ip]
            if ch == "\\" and ip + 1 < len(s):
                out.append(s[ip + 1])
                ip += 2
                continue
            if ch == delim:
                ip += 1
                break
            out.append(ch)
            ip += 1
    else:
        while ip < len(s) and s[ip] not in " \t\n":
            if s[ip] == "\\" and ip + 1 < len(s):
                out.append(s[ip + 1])
                ip += 2
                continue
            out.append(s[ip])
            ip += 1
    return "".join(out), ip


def invertd(m) -> np.ndarray:
    """mw_invertd: the inverse by IRAF's bundled reference LAPACK -- dgetf2
    (the unblocked LU with partial pivoting; dgetrf's block is 64) and dgetrs
    on each column of the identity in turn -- so the last bits are IRAF's,
    not numpy's (LAPACK's dgesv in another BLAS). m and the result are in
    row form; the Fortran a(i, j) is m[j - 1, i - 1]."""
    n = m.shape[0]
    a = [[float(m[j, i]) for j in range(n)] for i in range(n)]     # a[i][j] = A(i+1, j+1)
    ipiv = [0] * n
    sfmin = 2.2250738585072014e-308
    for j in range(n):                                             # dgetf2
        jp = j
        big = abs(a[j][j])
        for i in range(j + 1, n):
            if abs(a[i][j]) > big:
                big, jp = abs(a[i][j]), i
        ipiv[j] = jp
        if a[jp][j] != 0.0:
            if jp != j:
                a[j], a[jp] = a[jp], a[j]
            if j < n - 1:
                if abs(a[j][j]) >= sfmin:
                    r = 1.0 / a[j][j]
                    for i in range(j + 1, n):
                        a[i][j] = r * a[i][j]
                else:
                    for i in range(j + 1, n):
                        a[i][j] = a[i][j] / a[j][j]
        if j < n - 1:                                              # dger, alpha -1
            for jj in range(j + 1, n):
                if a[j][jj] != 0.0:
                    temp = -1.0 * a[j][jj]
                    for i in range(j + 1, n):
                        a[i][jj] = a[i][jj] + a[i][j] * temp
    # out[i][j] = N(i+1, j+1)
    out = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):                                           # dgetrs, one column
        b = [out[i][col] for i in range(n)]
        for i in range(n):                                         # dlaswp
            ip = ipiv[i]
            if ip != i:
                b[i], b[ip] = b[ip], b[i]
        for k in range(n):                                         # dtrsm lower, unit
            if b[k] != 0.0:
                for i in range(k + 1, n):
                    b[i] = b[i] - b[k] * a[i][k]
        for k in range(n - 1, -1, -1):                             # dtrsm upper, non-unit
            if b[k] != 0.0:
                if a[k][k] == 0.0:
                    raise np.linalg.LinAlgError("Singular matrix")
                b[k] = b[k] / a[k][k]
                for i in range(k):
                    b[i] = b[i] - b[k] * a[i][k]
        for i in range(n):
            out[i][col] = b[i]
    res = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            res[j, i] = out[i][j]
    return res


def _vmul(a, b):
    """mw_vmuld in row form: c = a . b, summed in IRAF's order."""
    n = len(b)
    c = np.zeros(n)
    for j in range(n):
        v = 0.0
        for i in range(n):
            v = v + a[j, i] * b[i]
        c[j] = v
    return c


def _mmul(a, b):
    """mw_mmuld in row form: c = a . b."""
    n = a.shape[0]
    c = np.zeros((n, n))
    for j in range(n):
        for i in range(n):
            v = 0.0
            for k in range(n):
                v = v + a[j, k] * b[k, i]
            c[j, i] = v
    return c


@dataclass
class Mwcs:
    ndim: int
    ltv: np.ndarray
    ltm: np.ndarray                              # row form: ltm[j, i] = LTM<i+1>_<j+1>
    systems: list
    current: int
    axmap: list | None = None                    # [(axno, axval)] when used
    warnings: list = field(default_factory=list)

    @property
    def wcs(self) -> System:
        return self.systems[self.current]


def loadim(header, naxis: int | None = None) -> Mwcs:
    """mw_openim / mw_loadim / iw_enterwcs."""
    iw = rfits(header, naxis)
    n = iw.ndim
    warnings: list[str] = []
    ltv = np.array([iw.ltv.get(i, 0.0) for i in range(1, n + 1)])
    if iw.find(TY_LTM) is not None:
        for i in range(1, n + 1):
            if max(abs(iw.ltm.get((i, j), 0.0)) for j in range(1, n + 1)) == 0.0:
                iw.ltm[(i, i)] = 1.0
                warnings.append(f"setting LTM{i}_{i} to {iraffmt.printf(1.0, 'g', 4)}")
        ltm = np.array([[iw.ltm.get((i, j), 0.0) for i in range(1, n + 1)]
                        for j in range(1, n + 1)])
    else:
        ltm = np.eye(n)
    sbuf: list = []
    physical = System("physical", n, sbuf=sbuf)
    physical.swattrs(0, "system", "physical")
    for i in range(1, n + 1):
        physical.swtype([i], "linear")
    logical = System("logical", n, sbuf=sbuf)
    logical.swattrs(0, "system", "logical")
    for i in range(1, n + 1):
        logical.swtype([i], "linear")
    logical.w, logical.cd = ltv, ltm
    systems = [physical, logical]
    have_wcs = any(c.type in (TY_CTYPE, TY_CRPIX, TY_CRVAL, TY_CD, TY_CDELT)
                   for c in iw.cards)
    if have_wcs:
        image = System("image", n, sbuf=sbuf)
        image.swattrs(0, "system", "image")
        _enterwcs(image, iw, n, header, warnings)
        name = image.gwattrs(0, "system")
        if name is not None:
            image.name = refstr(sbuf, name)
        systems.append(image)
    axmap = None
    if iw.find(TY_WAXMAP) is not None:
        words = iw.big(TY_WAXMAP, ERR).split()
        try:
            pairs = [(int(words[2 * i]), int(words[2 * i + 1])) for i in range(n)]
            if any(a != i + 1 for i, (a, _) in enumerate(pairs)):
                axmap = pairs
        except (ValueError, IndexError):
            warnings.append("cannot decode WAXMAP")
    return Mwcs(n, ltv, ltm, systems, 2 if len(systems) >= 3 else 0, axmap, warnings)


def _enterwcs(mw: System, iw: IW, n: int, header, warnings) -> None:
    raax, decax = 1, 2
    for axis in range(1, n + 1):
        rp = iw.ctype.get(axis)
        if rp is None:
            continue
        chars = []
        for ch in rp[:8]:
            if ch in " '":
                break
            chars.append("-" if ch == "_" else ch.lower())
        ctype = "".join(chars)
        if ctype == "linear":
            pass
        elif ctype == "sampled":
            npts = iw.wsvlen.get(axis, 0)
            words = iw.big(TY_WSVDATA, axis).split()
            pv, wv = [], []
            for i in range(npts):
                try:
                    pv.append(iraffmt.ctod(words[2 * i]))
                    wv.append(iraffmt.ctod(words[2 * i + 1]))
                except IndexError:
                    warnings.append(f"axis {axis}: Cannot read sampled WCS")
                    break
            mw.swtype([axis], "sampled")
            mw.samples[axis] = (pv, wv)
        elif ctype.startswith("ra--") or ctype[1:5] == "lon-":
            lon = not ctype.startswith("ra--")
            raax, decax = axis, 0
            for j in range(1, n + 1):
                cp = iw.ctype.get(j)
                if cp is None:
                    continue
                if lon:
                    if len(cp) > 4 and cp[4] in "-_" and cp[1:4] in ("LAT", "lat"):
                        decax = j
                        break
                elif len(cp) > 3 and cp[3] in "-_" and cp[:3] in ("DEC", "dec"):
                    decax = j
                    break
            if decax == 0:
                warnings.append(f"axis {axis}: Cannot locate the latitude axis")
            name = ctype[ctype.rfind("-") + 1:]
            attr = (f"axis 1: axtype={ctype[0]}lon axis 2: axtype={ctype[0]}lat" if lon
                    else "axis 1: axtype=ra axis 2: axtype=dec")
            mw.swtype([axis, decax], name, attr)
        elif ctype.startswith("dec-") or ctype[1:5] == "lat-":
            pass
        elif ctype.startswith("multispe"):
            if axis == 1:
                mw.swtype([1, 2], "multispec")
        else:
            mw.swattrs(axis, "label", ctype)
    cd = dict(iw.cd)
    if iw.find(TY_CD) is None:
        cd = {}
        for j in range(1, n + 1):
            for i in range(1, n + 1):
                cd[(i, j)] = 0.0
            cd[(j, j)] = 1.0
        if iw.find(TY_CDELT) is not None:
            # real / real: single precision, then cos in double
            theta = float(np.float32(np.float32(iw.crota) / np.float32(RADIAN)))
            ax1, ax2 = raax, decax
            c1, c2 = iw.cdelt.get(ax1, 0.0), iw.cdelt.get(ax2, 0.0)
            cd[(ax1, ax1)] = c1 * math.cos(theta)
            cd[(ax1, ax2)] = c1 * math.sin(theta)
            cd[(ax2, ax1)] = -c2 * math.sin(theta)
            cd[(ax2, ax2)] = c2 * math.cos(theta)
        for j in range(1, n + 1):
            if j in (raax, decax):
                continue
            cd[(j, j)] = iw.cdelt.get(j, 0.0)
    for i in range(1, n + 1):
        if max(abs(cd.get((i, j), 0.0)) for j in range(1, n + 1)) == 0.0:
            cd[(i, i)] = 1.0
            warnings.append(f"setting CD{i}_{i} to {iraffmt.printf(1.0, 'g', 4)}")
    o_cd = np.array([[cd.get((i, j), 0.0) for i in range(1, n + 1)] for j in range(1, n + 1)])
    o_ltm = np.array([[iw.ltm.get((i, j), 0.0) for i in range(1, n + 1)]
                      for j in range(1, n + 1)])
    have_ltm = iw.find(TY_LTM) is not None
    have_ltv = iw.find(TY_LTV) is not None
    mcd = _mmul(o_cd, o_ltm) if have_ltm else o_cd
    crpix = np.array([iw.crpix.get(i, 0.0) for i in range(1, n + 1)])
    if have_ltm or have_ltv:
        o_r = crpix - np.array([iw.ltv.get(i, 0.0) for i in range(1, n + 1)])
        r = _vmul(invertd(o_ltm), o_r) if have_ltm else o_r
    else:
        r = crpix
    mw.r = r
    mw.w = np.array([iw.crval.get(i, 0.0) for i in range(1, n + 1)])
    mw.cd = mcd
    for axis in range(0, n + 1):
        if any(c.type == TY_WATDATA and c.axis == axis for c in iw.cards):
            mw.swtype([axis], "", iw.big(TY_WATDATA, axis))


# ------------------------------------------------------------------ saving


def _put(header, key, value):
    """imaddf + imput: rewritten in place, or added at the end. A double is
    written as IRAF's kernel writes it (imputd: %0.*g in what fits in 20
    columns), the card's text included."""
    from astropy.io import fits

    if isinstance(value, float):
        from .rvsao import number_card

        card = fits.Card.fromstring(number_card(key, value))
    else:
        card = fits.Card(key, value)
    if key in header:
        i = header.index(key)
        del header[i]
        header.insert(i, card)
    else:
        header.append(card, bottom=True)


def _putarray(iw: IW, header, new, old, fmt, type_, index=0):
    for axis in range(1, len(new) + 1):
        v = float(new[axis - 1])
        if fp_equald(v, 0.0):
            continue
        cp = iw.find(type_, axis, index)
        if fp_equald(v, old.get(axis, 0.0)):
            if cp is not None:
                cp.updated = True
            continue
        _put(header, fmt % axis, v)
        if cp is not None:
            cp.updated = True


def _putstr(iw: IW, header, text, axis, type_, fmt1, fmt2, max_index):
    for index, start in enumerate(range(0, len(text), MAX_FITSCOLS), start=1):
        chunk = text[start:start + MAX_FITSCOLS]
        cp = iw.find(type_, axis, index)
        fmt = fmt2 if max_index > 0 and index > max_index else fmt1
        key = fmt % ((axis, index) if axis >= 0 else (index,))
        old = None
        if cp is not None:
            old = cp.image[IDB_STARTVALUE + 1:IDB_STARTVALUE + 1 + MAX_FITSCOLS]
        if old != chunk:
            _put(header, key, chunk)
        if cp is not None:
            cp.updated = True


def _ctype(mw: Mwcs, axis: int) -> str:
    wp = mw.wcs
    fno = wp.axclass.get(axis, 0)
    if fno == 0:
        ctype = "LINEAR  "
        label = wp.gwattrs(axis, "label")
        if label is not None:
            label = "".join(label.upper().split())
            if (len(label) <= 8 and label != "SAMPLED" and not label.startswith("RA--")
                    and not label.startswith("DEC-") and label[1:4] != "LON"
                    and label[1:4] != "LAT"):
                ctype = label.ljust(8)
        return ctype
    name, axes = wp.funcs[fno - 1]
    if not FUNCTIONS.get(name, False):
        return name.upper().ljust(8)[:8]
    idec = 0
    axtype = ""
    for i in (1, 2):
        value = wp.gwattrs(axes[i - 1], "axtype") if i - 1 < len(axes) else None
        if value is None:
            continue
        axtype = value[:4].lower()
        if axtype == "ra" or axtype[1:] == "lon":
            idec = 3 - i
            break
        if axtype == "dec" or axtype[1:] == "lat":
            idec = i
            break
    if idec == 0:
        idec = 2
    if len(axes) >= idec and axes[idec - 1] == axis:
        if axtype in ("ra", "dec"):
            base = "DEC-----"
        elif axtype[1:] in ("lon", "lat"):
            base = f"{axtype[0]}LAT----"
        else:
            base = "DEC-----"
    elif axtype in ("ra", "dec"):
        base = "RA------"
    elif axtype[1:] in ("lon", "lat"):
        base = f"{axtype[0]}LON----"
    else:
        base = "RA------"
    op = max(1, 8 - len(name) + 1)
    return (base[:op - 1] + name)[:8].upper()


def _wat_text(wp: System, axis: int) -> str:
    parts = []
    for a, name, value in wp.attrs:
        if a != axis:
            continue
        if any(ch in " \t" for ch in value):
            parts.append(f'{name} = "{value}"')
        else:
            parts.append(f"{name}={value}")
    return " ".join(parts)


def saveim(mw: Mwcs, header, naxis: int | None = None) -> None:
    """mw_saveim: the WCS written into an (astropy) header in place."""
    iw = rfits(header, naxis)
    n = mw.ndim
    cp = iw.find(TY_WCSDIM)
    if cp is None or iw.ndim != n:
        _put(header, "WCSDIM", n)
    if cp is not None:
        cp.updated = True
    wp = mw.wcs
    if len(mw.systems) > 2:
        for axis in range(1, n + 1):
            ctype = _ctype(mw, axis)
            old = iw.ctype.get(axis)
            cp = iw.find(TY_CTYPE, axis)
            if old is None or old[:8] != ctype[:8]:
                _put(header, f"CTYPE{axis}", ctype)
            if cp is not None:
                cp.updated = True
        o_r = wp.r if wp.r is not None else np.zeros(n)
        o_cd = wp.cd if wp.cd is not None else np.eye(n)
        if wp.w is not None:
            _putarray(iw, header, wp.w, iw.crval, "CRVAL%d", TY_CRVAL)
        n_r = _vmul(mw.ltm, o_r)
        n_r = mw.ltv + n_r
        _putarray(iw, header, n_r, iw.crpix, "CRPIX%d", TY_CRPIX)
        n_cd = _mmul(o_cd, invertd(mw.ltm))
        output_cdelt = n == 1 or (n == 2 and fp_equald(n_cd[0, 1], 0.0)
                                  and fp_equald(n_cd[1, 0], 0.0))
        if output_cdelt:
            for j in range(1, n + 1):
                cdelt = float(n_cd[j - 1, j - 1])
                cp = iw.find(TY_CDELT, j)
                if cp is None or not fp_equald(iw.cdelt.get(j, 0.0), cdelt):
                    _put(header, f"CDELT{j}", cdelt)
                if cp is not None:
                    cp.updated = True
        for j in range(1, n + 1):
            old = {i: iw.cd.get((i, j), 0.0) for i in range(1, n + 1)}
            _putarray(iw, header, n_cd[j - 1], old, f"CD{j}_%d", TY_CD, j)
    _putarray(iw, header, mw.ltv, iw.ltv, "LTV%d", TY_LTV)
    for j in range(1, n + 1):
        old = {i: iw.ltm.get((i, j), 0.0) for i in range(1, n + 1)}
        _putarray(iw, header, mw.ltm[j - 1], old, f"LTM%d_{j}", TY_LTM, j)
    if mw.axmap is not None:
        text = "".join(f"{a} {v} " for a, v in mw.axmap)
        _putstr(iw, header, text, ERR, TY_WAXMAP, "WAXMAP%02d", "", 0)
    for axis in range(0, n + 1):
        text = _wat_text(wp, axis)
        if text:
            _putstr(iw, header, text, axis, TY_WATDATA, "WAT%d_%03d", "WAT%d%04d", 999)
    for axis in range(1, n + 1):
        if axis not in wp.samples:
            continue
        pv, wv = wp.samples[axis]
        npts = len(pv)
        if npts == 0:
            continue
        cp = iw.find(TY_WSVLEN, axis)
        if iw.wsvlen.get(axis, 0) != npts:
            _put(header, f"WSV{axis}_LEN", npts)
        if cp is not None:
            cp.updated = True
        g = f"%0.{NDIGITS_DP}g"
        text = "".join(f"{g % p} {g % w} " for p, w in zip(pv, wv, strict=True))
        _putstr(iw, header, text, axis, TY_WSVDATA, "WSV%d_%03d", "WSV%d%04d", 999)
    for c in iw.cards:
        if not c.updated and c.keyword:
            header.remove(c.keyword, ignore_missing=True)
