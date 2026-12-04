"""IRAF's coordinate-list rewriting, pkg/images/lib/liststr.gx.

The tasks that transform columns of a text file -- geoxytran, and imcoords'
ccxymatch, wcsctran, skyctran and their kin -- rewrite each line in place: the
line split into fields, each field with the white space before it, the fields
transformed replaced by their new values printed at least as wide as they were
and with at least as many significant digits as they were written with
(min_sigdigits, 7 by default), every other field copied as it was.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import numpy as np

from . import iraffmt
from .apphot_text import fprintf

TABSIZE = 8


def detab(line: str) -> str:
    """strdetab: tabs to the next multiple of eight columns."""
    return line.expandtabs(TABSIZE)


def find_fields(line: str) -> list[int]:
    """li_find_fields: where each field starts, 0-based, its white space
    included, and one more for the end; len - 1 fields."""
    pos = [0]
    in_field = False
    ip = 0
    while ip < len(line) and line[ip] != "\n":
        if line[ip] not in " \t":
            in_field = True
        elif in_field:
            in_field = False
            pos.append(ip)
        ip += 1
    pos.append(ip)
    return pos


def field(line: str, pos: list[int], n: int) -> str:
    """Field n (1-based), with the white space before it."""
    return line[pos[n - 1]:pos[n]]


def get_num(text: str, double: bool):
    """li_get_num: (value, significant digits), or (None, 0) when the field is
    not a number. A real is ctor's: ctod's double rounded to single."""
    words = text.split()
    if not words:
        return None, 0
    word = words[0]
    value = iraffmt.ctod(word)
    if value is None:
        # ctod stops at the first character that is not part of a number
        for end in range(len(word) - 1, 0, -1):
            value = iraffmt.ctod(word[:end])
            if value is not None:
                break
        if value is None:
            return None, 0
    if word.startswith("INDEF"):
        return (value if double else 1.6e38), 0
    nsdig = 0
    for ch in word:
        if ch in "eEdD":
            break
        if ch.isdigit():
            nsdig += 1
    return (value if double else float(np.float32(value))), nsdig


def format_field(value, fmt: str, nsdig: int, width: int, min_sigdigits: int) -> str:
    """li_format_field: %*.*g at least as wide as the field and with at least
    min_sigdigits digits, or the user's format."""
    if not fmt:
        digits = max(min_sigdigits, nsdig)
        w = max(width, digits + 1)
        return fprintf(f"%{w}.{digits}g", value)
    return fprintf(fmt, value)


def pack_line(line: str, pos: list[int], values: dict, min_sigdigits: int) -> str:
    """li_pack_line / li_npack_line: the line with the fields in `values`
    ({field: (value, format, nsdig)}) replaced, a newline at the end."""
    out = ""
    nfields = len(pos) - 1
    for n in range(1, nfields + 1):
        width = pos[n] - pos[n - 1]
        if n in values:
            value, fmt, nsdig = values[n]
            text = format_field(value, fmt, nsdig, width, min_sigdigits)
        else:
            text = line[pos[n - 1]:pos[n - 1] + width]
        if n > 1 and text[:1] and not text[:1].isspace():
            out += " "
        out += text
    return out + "\n"


def append_line(line: str, values: list, min_sigdigits: int) -> str:
    """li_append_line / li_nappend_line: the line, two blanks, and the values
    (value, format, nsdig) separated by one blank."""
    out = line.rstrip("\n") + "  "
    out += " ".join(format_field(v, f, n, 0, min_sigdigits) for v, f, n in values)
    return out + "\n"
