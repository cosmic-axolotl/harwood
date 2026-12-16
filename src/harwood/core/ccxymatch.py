"""IRAF's ccxymatch (images.imcoords): a pixel list matched against a list of
celestial coordinates, ported from t_ccxymatch.x.

The sky list is first projected onto the tangent plane about a reference
point (lngref/latref, or the list's mean) and measured in arcseconds; from
there the matching is xyxymatch's (core/xyxymatch.py) -- the initial linear
transformation from tie points or from xin, xmag, xrotation..., then tolerance
or Groth's triangles -- with two differences that are IRAF's: the input
triangles have a tolerance of their own, in pixels (ptolerance), and the
transformed input list is thinned with separation (arcsec), not pseparation,
which t_ccxymatch reads and never uses. The output pairs the reference's ra
and dec, as given, with the input's x and y.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import iraffmt
from . import skywcs as SK
from . import xyxymatch as X
from .apphot_text import fprintf
from .ccmap import celtostd

f32 = np.float32


@dataclass
class SkyList:
    """rg_rdlli: the ra / dec as read, their standard coordinates in arcsec
    (real, as IRAF keeps them) and line numbers, all 1-based."""

    lng: list[float]
    lat: list[float]
    x: np.ndarray
    y: np.ndarray
    lines: np.ndarray
    lngref: float | None
    latref: float | None

    @property
    def n(self) -> int:
        return len(self.lng) - 1


def _ctod(word: str):
    v = iraffmt.ctod(word)
    if v is None or abs(v) >= 1e307:
        return None
    return v


def read_sky(text: str, lngcolumn: int, latcolumn: int, projstr: str, lngref, latref,
             lngunits: int, latunits: int) -> SkyList:
    """rg_rdlli."""
    lng, lat, lines = [0.0], [0.0], [0]
    for number, line in enumerate(text.splitlines(), 1):
        words = line.split()
        if len(words) < max(lngcolumn, latcolumn):
            continue
        a, b = _ctod(words[lngcolumn - 1]), _ctod(words[latcolumn - 1])
        if a is None or b is None:
            continue
        lng.append(a)
        lat.append(b)
        lines.append(number)
    npts = len(lng) - 1
    if npts > 0:
        tlng = sum(lng[1:]) / npts if lngref is None else lngref
        tlat = sum(lat[1:]) / npts if latref is None else latref
        xi, eta = celtostd(projstr, lng[1:], lat[1:], tlng, tlat, lngunits, latunits)
        x = np.array([0.0, *[v * 3600.0 for v in xi]]).astype(f32)
        y = np.array([0.0, *[v * 3600.0 for v in eta]]).astype(f32)
    else:
        tlng, tlat = lngref, latref
        x = y = np.zeros(1, dtype=f32)
    return SkyList(lng, lat, x, y, np.array(lines), tlng, tlat)


def _pairs(line: str | None, ntie: int, number) -> list[tuple[float, float]]:
    """The fscan of rg_getreftie / rg_getrefcel: up to three pairs, but no
    more than ntie (one at least)."""
    if line is None:
        return []
    vals = []
    for word in line.split()[:6]:
        v = number(word)
        if v is None:
            break
        vals.append(v)
    n = min(len(vals) // 2, max(ntie, 1), 3)
    return [(vals[2 * i], vals[2 * i + 1]) for i in range(n)]


def ref_ties(line, projstr, lngref, latref, lngunits, latunits):
    """rg_getrefcel: the reference tie points, in standard arcsec."""
    pts = _pairs(line, 3, _ctod)
    if not pts:
        return []
    xi, eta = celtostd(projstr, [p[0] for p in pts], [p[1] for p in pts],
                       lngref, latref, lngunits, latunits)
    return [(f32(a * 3600.0), f32(b * 3600.0)) for a, b in zip(xi, eta, strict=True)]


def in_ties(line, ntie):
    """rg_getreftie: the input tie points, in pixels."""
    def real(word):
        try:
            return float(f32(float(word)))
        except ValueError:
            return None
    return [(f32(a), f32(b)) for a, b in _pairs(line, ntie, real)]


@dataclass
class Match:
    pairs: list[tuple[int, int]] = field(default_factory=list)
    matched: np.ndarray | None = None
    columns: bool = False
    message: str = ""
    ninter: int = 0


@dataclass
class RefState:
    """What t_ccxymatch keeps per reference list: its sort index and its
    triangles. rg_match rebuilds the triangles in place (and nreftri, passed
    by reference), so a second input against the same list starts from what
    the first left -- as in IRAF."""

    index: list[int]
    n: int
    tri: object
    ntri: int


def ref_state(ref: SkyList, tolerance, matching, separation, nmatch, ratio) -> RefState:
    refindex, nref = X.sort_unique(ref.x, ref.y, ref.n, separation)
    reftri = None
    if matching != "triangles":
        nreftri = nref
    elif nref > 2:
        nrmax = X.ncombinations(min(nref, nmatch))
        reftri = X.triangles(ref.x, ref.y, refindex, nref, nrmax, nmatch, tolerance, ratio)
        nreftri = reftri.n
    else:
        nreftri = 0
    return RefState(refindex, nref, reftri, nreftri)


def match(ref: SkyList, st: RefState, xin, yin, coeff, tolerance, ptolerance, matching,
          separation, nmatch, ratio, nreject) -> Match:
    """The heart of t_ccxymatch, after the tie points."""
    ntref, ntin = ref.n, len(xin) - 1
    refindex, nref, reftri = st.index, st.n, st.tri
    nreftri = st.ntri if reftri is None or matching != "triangles" else reftri.n
    m = Match()
    if ntref <= 0:
        m.message = "    The reference coordinate list is empty"
        return m
    if ntin <= 0:
        m.message = "    The input coordinate list is empty"
        return m
    if nreftri <= 0:
        m.message = "    No valid reference triangles can be defined"
        return m
    xt, yt = X.apply(coeff, xin, yin)
    listindex, nlist = X.sort_unique(xt, yt, ntin, separation)
    if matching != "triangles":
        m.columns = True
        m.pairs = X.intersect(ref.x, ref.y, refindex, nref, xt, yt, listindex, nlist,
                              tolerance)
        return m
    if nlist <= 2:
        m.message = "\tThe input coordinate list has < 3 stars"
        return m
    assert reftri is not None
    ninmax = X.ncombinations(min(max(nlist, nref), nmatch))
    intri = X.triangles(xt, yt, listindex, nlist, ninmax, nmatch, ptolerance, ratio)
    ninter = 0
    if intri.n <= 0:
        m.message = "    No valid input triangles can be defined"
    else:
        ninter = X.match_triangles(ref.x, ref.y, refindex, nref, ntref, xt, yt, listindex,
                                   nlist, ntin, reftri, intri, reftri.tri.shape[0] - 1,
                                   ninmax, tolerance, ratio, nreject, ptolerance)
    m.columns = True
    if nref <= nmatch and nlist <= nmatch:
        m.pairs = [(int(reftri.tri[i, X.MATCH]), int(intri.tri[i, X.MATCH]))
                   for i in range(1, ninter + 1)]
        return m
    solved = None
    if ninter > 0:
        r = [int(reftri.tri[i, X.MATCH]) for i in range(1, ninter + 1)]
        k = [int(intri.tri[i, X.MATCH]) for i in range(1, ninter + 1)]
        solved = X.tie_coeff(ref.x[r], ref.y[r], xin[k], yin[k])
    m.matched = solved if solved is not None else coeff
    xt, yt = X.apply(m.matched, xin, yin)
    listindex, nlist = X.sort_unique(xt, yt, ntin, separation)
    m.pairs = X.intersect(ref.x, ref.y, refindex, nref, xt, yt, listindex, nlist,
                          tolerance)
    return m


def default_formats(lngunits: int, latunits: int, lngformat: str, latformat: str):
    """t_ccxymatch's defaults."""
    def pick(units, given, sexa):
        if given:
            return given
        if units in (SK.HOURS, SK.DEGREES):
            return sexa
        if units == SK.RADIANS:
            return "%13.7g"
        return "%10.3f"
    return pick(lngunits, lngformat, "%13.3h"), pick(latunits, latformat, "%13.2h")


COLUMNS = ("# Column definitions\n"
           "#    Column 1: Reference Ra / Longitude coordinate\n"
           "#    Column 2: Reference Dec / Latitude coordinate\n"
           "#    Column 3: Input X coordinate\n"
           "#    Column 4: Input Y coordinate\n"
           "#    Column 5: Reference line number\n"
           "#    Column 6: Input line number\n"
           "\n")


def ties_text(ties, comment: bool) -> str:
    """The tie point lines of rg_wlincoeff (comment) or rg_plincoeff."""
    if not ties:
        return ""
    lead = "#     " if comment else "    "
    out = "".join(fprintf(f"{lead}tie point: %3d  ref: %9.3f %9.3f  input: %9.3f %9.3f\n",
                          i, float(rx), float(ry), float(lx), float(ly))
                  for i, (rx, ry, lx, ly) in enumerate(ties, 1))
    return out + ("#\n" if comment else "\n")


def coeff_text(title: str, c, comment: bool) -> str:
    if comment:
        lines = X._coeff_lines(title, c, "  xi", " eta")
    else:
        lines = X._coeff_lines(title, c, "  xi", " eta", lead="", indent="    ", end="",
                                dxlead="    ")
    return "\n".join(lines) + "\n"


def pair_lines(m: Match, ref: SkyList, xin, yin, ilines, formats) -> str:
    """rg_lmwrite / rg_llintersect."""
    lf, bf, xf, yf = (f or "%13.7g" for f in formats)
    fmt = f"{lf} {bf}  {xf} {yf}  %5d %5d\n"
    return "".join(fprintf(fmt, ref.lng[r], ref.lat[r], float(xin[k]), float(yin[k]),
                           int(ref.lines[r]), int(ilines[k])) for r, k in m.pairs)
