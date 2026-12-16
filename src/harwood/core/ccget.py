"""IRAF's ccget (images.imcoords): the records of a text catalogue that fall
in a field on the sky, ported from t_ccget.x.

A record is kept when its ra / dec lie within the field's limits (cc_limits:
a box in dec, widened in ra by the cosine of the dec edge nearer the pole)
and within half the ra width at its own dec. What is written is chosen by
expressions: c[*] (the record as it is), c[2-5] (columns), a column's name,
or anything evvexpr evaluates over the columns -- with the ra and dec
rewritten in another system when one is asked for. The quirks are IRAF's:
the expressions are split at every comma (inside parentheses too) and
written without their blanks, "c[3]" alone selects nothing, a format is at
most nine characters, and the coordinates are transformed once more for each
column-range expression.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import evexpr, evvexpr, liststr
from . import skywcs as SK
from .apphot_text import fprintf
from .mwctran import degtorad, radtodeg

MAX_NCOLUMNS = 100
SZ_EFORMATS = 9
INDEFI = None

IDENTIFIER, NUMBER, OPERATOR, PUNCTUATION, STRING, CHARCON, EOS, NEWLINE, UNKNOWN = range(
    1, 10)
# tokdata.inc: the class of each printable character, ' ' + 1 onwards
_CLASS = [3, 5, 3, 1, 3, 3, 5, 4, 4, 3, 3, 4, 3, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 4,
          3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
          1, 1, 1, 1, 4, 4, 4, 3, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
          1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 3, 4, 3, 8]


def _class(ch: str) -> int:
    i = max(1, min(95, ord(ch) - 32))
    return _CLASS[i - 1]


def ctotok(s: str, ip: int):
    """ctotok: (token, text, ip), ip 0-based."""
    n = len(s)
    while ip < n and s[ip] in " \t":
        ip += 1
    if ip >= n:
        return EOS, "", ip
    ch = s[ip]
    if ch == "\n":
        return NEWLINE, "\n", ip + 1
    if ord(ch) <= 32:
        j = ip
        while ip < n and ord(s[ip]) <= 32:
            ip += 1
        return UNKNOWN, s[j:ip], ip
    if ch == '"':                                   # ctowrd: the quotes dropped
        j = ip + 1
        k = s.find('"', j)
        k = n if k < 0 else k
        return STRING, s[j:k], min(k + 1, n)
    if ch in "'\\":                                 # cctoc
        k = s.find("'", ip + 1) if ch == "'" else ip + 1
        k = ip + 2 if k < 0 else k + 1
        return CHARCON, s[ip:k], k
    kind, nchars = evexpr.lexnum(s, ip)
    if kind != evexpr.NON:
        return NUMBER, s[ip:ip + nchars], ip + nchars
    cls = _class(ch)
    if cls == IDENTIFIER and not ch.isalpha():
        cls = OPERATOR
    elif cls == PUNCTUATION:
        return PUNCTUATION, ch, ip + 1
    j = ip
    ip += 1
    while ip < n and ord(s[ip]) > 32 and _class(s[ip]) == cls:
        ip += 1
    return cls, s[j:ip], ip


def _names(text: str, ip: int, identifiers: bool):
    """cc_cnames (identifiers) / cc_enames: the next name of a comma or blank
    separated list, (name or None at the end, ip)."""
    name = ""
    while ip < len(text):
        token, tok, ip = ctotok(text, ip)
        if tok == "":
            continue
        if token == PUNCTUATION and tok == ",":
            if not name:
                continue
            break
        if identifiers and token != IDENTIFIER:
            name = ""
            continue
        name += tok
        if identifiers and ip < len(text) and text[ip] == " ":
            if not name:
                continue
            break
    if ip >= len(text) and not name:
        return None, ip
    return name, ip


def _ctoi(s: str, ip: int):
    """ctoi: (value or None, ip)."""
    j = ip
    while j < len(s) and s[j] in " \t":
        j += 1
    k = j
    if k < len(s) and s[k] in "+-":
        k += 1
    d = k
    while k < len(s) and s[k].isdigit():
        k += 1
    if k == d:
        return None, ip
    return int(s[j:k]), k


@dataclass
class Columns:
    """cc_dinit."""

    names: list[str]
    lng: int
    lat: int


def columns(aliases: str, lngname: str, latname: str) -> Columns:
    names, ip = [], 0
    for i in range(1, MAX_NCOLUMNS + 1):
        name, ip = _names(aliases, ip, True)
        if name is None or ctotok(name, 0)[0] != IDENTIFIER:
            name = f"c{i}"
        names.append(name.lower())

    def find(given):
        v, _ = _ctoi(given, 0)
        if v is not None:
            return v
        return names.index(given) + 1 if given in names else 0

    lng = find(lngname)
    lng = 2 if lng <= 0 else lng
    lat = find(latname)
    lat = lng + 1 if lat <= 0 else lat
    return Columns(names, lng, lat)


@dataclass
class Expressions:
    """cc_einit and cc_edecode."""

    exprs: list[str]
    formats: list[str]
    ranges: list = field(default_factory=list)
    lngformat: str = ""
    latformat: str = ""


def expressions(exprs: str, formats: str, lngformat: str, latformat: str,
                cols: Columns) -> Expressions:
    out, ip = [], 0
    for _ in range(20):
        e, ip = _names(exprs, ip, False)
        if e is None:
            break
        out.append(e.lower())
    fmts, ip = [], 0
    for _ in out:
        f, ip = _names(formats, ip, False)
        if f is None:
            break
        fmts.append(f)
    fmts += [""] * (len(out) - len(fmts))
    ec = Expressions(out, fmts, lngformat=lngformat[:SZ_EFORMATS],
                     latformat=latformat[:SZ_EFORMATS])
    for e in out:
        r = (0, 0, 0)                      # calloc'd: neither a range nor INDEFI
        lindex, rindex = e.rfind("[") + 1, e.rfind("]") + 1
        if e.startswith("c") and lindex == 2 and rindex > lindex:
            if e[lindex:lindex + 1] == "*":
                c1, c2 = 1, MAX_NCOLUMNS
            else:
                c1, ip2 = _ctoi(e, lindex)
                if c1 is None or not 1 <= c1 <= MAX_NCOLUMNS:
                    c1 = 0
                c2, _ = _ctoi(e, ip2)
                c2 = 0 if c2 is None else -c2
                if not 1 <= c2 <= MAX_NCOLUMNS:
                    c2 = 0
            if c1 > 0 and c2 > c1:
                r = (c1, c2, 1)
        elif ctotok(e, 0)[0] == IDENTIFIER:
            if e in cols.names:
                j = cols.names.index(e) + 1
                r = (j, j, 1)
            else:
                r = (INDEFI, INDEFI, INDEFI)
        else:
            r = (INDEFI, INDEFI, INDEFI)
        ec.ranges.append(r)
    return ec


def limits(catcoo: SK.Coo, lngcenter: float, latcenter: float, lngwidth: float,
           latwidth: float):
    """cc_limits, in degrees."""
    def todeg(v, units):
        if units == SK.HOURS:
            return 15.0 * v
        if units == SK.RADIANS:
            return radtodeg(v)
        return v
    tlng = todeg(lngcenter, catcoo.nlngunits)
    tlat = todeg(latcenter, catcoo.nlatunits)
    dlat1 = tlat - 0.5 * latwidth
    if dlat1 <= -90.0:
        return 0.0, 360.0, -90.0, min(tlat + 0.5 * latwidth, 90.0)
    dlat2 = tlat + 0.5 * latwidth
    if dlat2 >= 90.0:
        return 0.0, 360.0, max(tlat - 0.5 * latwidth, -90.0), 90.0
    cosdec = np.cos(degtorad(dlat2)) if tlat > 0.0 else np.cos(degtorad(dlat1))
    half = 0.5 * lngwidth / float(cosdec)
    if half >= 180.0:
        return 0.0, 360.0, dlat1, dlat2
    dlng1 = tlng - half
    if dlng1 < 0.0:
        dlng1 += 360.0
    dlng2 = tlng + half
    if dlng2 > 360.0:
        dlng2 -= 360.0
    return dlng1, dlng2, dlat1, dlat2


def _getop(record: str, pos: list[int], cols: Columns):
    """cc_getop."""
    def getop(name: str):
        if name not in cols.names:
            raise evvexpr.ExprError(f"Column '{name}' not found")
        column = cols.names.index(name) + 1
        if column >= len(pos):                 # past the record's fields
            return evvexpr.Op(evvexpr.CHAR, "")
        offset, csize = pos[column - 1], pos[column] - pos[column - 1]
        text = record[offset:]
        kind, _n = evexpr.lexnum(text, 0)
        if kind in (evexpr.OCT, evexpr.DEC, evexpr.HEX):
            v, _ = _ctoi(text, 0)
            return evvexpr.scalar(evvexpr.INT, 0 if v is None else v)
        if kind == evexpr.REAL:
            from .iraffmt import ctod
            v = ctod(text.split()[0]) if text.split() else None
            return evvexpr.scalar(evvexpr.DOUBLE, 0.0 if v is None else v)
        return evvexpr.Op(evvexpr.CHAR, record[offset:offset + csize])
    return getop


def _value_text(o: evvexpr.Op, fmt: str) -> str:
    use = fmt if fmt.startswith("%") else None
    if o.type == evvexpr.BOOL:                  # fmtio's %b: YES / NO
        text = fprintf(use or "%5b", int(o.value))
        return text.replace("yes", "YES").replace("no", "NO")
    if o.type == evvexpr.CHAR:
        return fprintf(use or "  %s", str(o.value))
    if o.type in (evvexpr.INT, evvexpr.SHORT, evvexpr.LONG):
        return fprintf(use or "  %10d", int(o.value))
    return fprintf(use or "  %10g", float(o.value))


def select(text: str, cols: Columns, ec: Expressions, catcoo: SK.Coo,
           outcoo: SK.Coo | None, lngcenter: float, latcenter: float, lngwidth: float,
           lims) -> list[str]:
    """cc_select: the lines written."""
    dlng1, dlng2, dlat1, dlat2 = lims

    def todeg(v, units):
        if units == SK.HOURS:
            return 15.0 * v
        if units == SK.RADIANS:
            return radtodeg(v)
        return v
    dlngcenter = todeg(lngcenter, catcoo.nlngunits)
    out = []
    whole = outcoo is None and bool(ec.exprs) and ec.exprs[0] in ("*", "c[*]")
    for raw in text.splitlines(keepends=True):
        stripped = raw.lstrip(" \t")
        if stripped.startswith("#") or stripped.strip("\n") == "":
            continue
        record = liststr.detab(raw)
        if not record.endswith("\n"):
            record += "\n"
        pos = liststr.find_fields(record)
        ncols = len(pos) - 1
        if cols.lng > ncols:
            continue
        tlng, _ = liststr.get_num(liststr.field(record, pos, cols.lng), True)
        if tlng is None or cols.lat > ncols:
            continue
        tlat, _ = liststr.get_num(liststr.field(record, pos, cols.lat), True)
        if tlat is None:
            continue
        tlng, tlat = float(tlng), float(tlat)
        dlng = todeg(tlng, catcoo.nlngunits)
        dlat = todeg(tlat, catcoo.nlatunits)
        if dlat < dlat1 or dlat > dlat2:
            continue
        if dlng1 < dlng2:
            if not dlng1 <= dlng <= dlng2:
                continue
            dist = abs(dlng - dlngcenter)
        else:
            if dlng2 < dlng < dlng1:
                continue
            tmplng = dlng - 360.0 if dlng > dlng1 else dlng
            tc = dlngcenter - 360.0 if dlngcenter > dlng1 else dlngcenter
            dist = abs(tmplng - tc)
        if abs(2.0 * dist * float(np.cos(degtorad(dlat)))) > lngwidth:
            continue
        if whole:
            out.append(record)
            continue
        lngoffset, latoffset = pos[cols.lng - 1], pos[cols.lat - 1]
        buf = ""
        for e, (c1, c2, step), fmt in zip(ec.exprs, ec.ranges, ec.formats, strict=True):
            if c1 is None:
                o = evvexpr.Expression(e).evaluate(_getop(record, pos, cols), False)
                buf += _value_text(o, fmt)
            elif c1 >= 1 and c2 <= MAX_NCOLUMNS:
                if outcoo is not None:
                    (tlng,), (tlat,) = SK.ultran(catcoo, outcoo, [tlng], [tlat])
                for j in range(max(1, c1), min(c2, ncols) + 1, step):
                    o1, o2 = pos[j - 1], pos[j]
                    if outcoo is not None and o1 == lngoffset:
                        buf += fprintf(ec.lngformat, tlng)
                    elif outcoo is not None and o1 == latoffset:
                        buf += fprintf(ec.latformat, tlat)
                    else:
                        buf += record[o1:o2]
        if buf:
            out.append(buf + "\n")
    return out
