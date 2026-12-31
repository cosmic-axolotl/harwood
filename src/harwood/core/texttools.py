"""IRAF's utilities for text and numbers: bases, detab, entab, translit, split and urand.

From iraf-community 2.18: pkg/utilities, and pkg/xtools/gstrdetab.x, gstrentab.x and
gstrsettab.x. See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np

from . import iraffmt
from .artdata import new_state, urand
from .jit import jit
from .lists import _cctoc, _printable

# ------------------------------------------------------------- bases


def integer(text: str) -> int | None:
    """An integer as the cl takes it: 256, 0ffx or 100x in hexadecimal, 400b in octal; and
    0xff, 0o377 and 0b11 as in other languages."""
    s = text.strip().lower()
    sign = -1 if s.startswith("-") else 1
    s = s[1:] if s[:1] in ("-", "+") else s
    for pattern, base in ((r"0x([0-9a-f]+)", 16), (r"0o([0-7]+)", 8), (r"0b([01]+)", 2),
                          (r"([0-9][0-9a-f]*)x", 16), (r"([0-7]+)b", 8), (r"([0-9]+)", 10)):
        found = re.fullmatch(pattern, s)
        if found:
            return sign * int(found[1], base)
    return None


def size_of(value: int) -> int:
    """The bytes a value needs: 1, 2 or 4, or 0 when it is past 32 bits."""
    for size in (1, 2, 4):
        if -(1 << (8 * size - 1)) <= value < 1 << (8 * size):
            return size
    return 0


def bases(value: int, nbyte: int, verbose: bool) -> list[str]:
    """bases.cl's line, with its labels. nbyte 0 is as many as the value needs."""
    size = nbyte or size_of(value)
    bits = 8 * size
    unsigned = value + (1 << bits) if value < 0 else value
    ascii_ = 0 <= value <= 0x7F
    width, hexa, octal = {1: (4, 2, 3), 2: (6, 4, 6), 4: (11, 8, 11)}[size]
    out = []
    if verbose:
        out.append({1: " dec  hex  oct  ", 2: "  dec    hex    octal  ",
                    4: "      dec       hex        octal     "}[size]
                   + " 7654 3210" * size
                   + (" unsigned" if value < 0 else "  ascii" if ascii_ else ""))
    low = format(unsigned & ((1 << bits) - 1), f"0{bits}b")
    line = f"{value:{width}d}  {unsigned:0{hexa}X}x  {unsigned:0{octal}o}b "
    line += "".join(" " + low[i:i + 4] for i in range(0, bits, 4))
    if value < 0:
        line += f"  {unsigned}"
    elif ascii_:
        # The quotes and the backslash are as they are
        shown = chr(value) if chr(value) in "\"'\\" else _printable(chr(value))
        shown = shown if value else "\\000"
        line += f"  {shown:>3}"
    return [*out, line]


# ------------------------------------------------------------- tabs

def tab_stops(text: str) -> Callable[[int], bool] | None:
    """decode_tablist: is there a stop at this column, from 1? None for a list that is not
    one. A tab past the last stop of a list goes on one blank."""
    s = text.strip() or "9 +8"
    regular = re.fullmatch(r"(\d+)[\s,]*\+\s*(\d+)", s)
    if regular:
        first, step = int(regular[1]), int(regular[2])
        return (lambda c: c >= first and (c - first) % step == 0) if step else None
    items = [v for v in re.split(r"[\s,]+", s) if v]
    if not items or not all(re.fullmatch(r"\d+", v) for v in items):
        return None
    stops = {int(v) for v in items}
    last = max(stops)
    return lambda c: c in stops or c > last


def detab(line: str, stop: Callable[[int], bool]) -> str:
    out: list[str] = []
    for ch in line:
        out.append(" " if ch == "\t" else ch)
        while ch == "\t" and not stop(len(out) + 1):
            out.append(" ")
    return "".join(out)


def entab(line: str, tablist: str) -> str:
    """Blanks up to a stop become a tab. Not past the last stop of a list: detab and other
    programs do not agree about what a tab is there."""
    stop, out, ip = tab_stops(tablist), [], 0
    numbers = [int(v) for v in re.findall(r"\d+", tablist)]
    last = max(numbers) if numbers and "+" not in tablist else None
    while ip < len(line):
        ahead = ip
        while line[ahead:ahead + 1] == " ":
            ahead += 1
            if stop(ahead + 1) and (last is None or ahead + 1 <= last):
                out.append("\t")
                ip = ahead
        out.append(" " * (ahead - ip))
        ip = ahead
        if ip < len(line):
            out.append(line[ip])
            ip += 1
    return "".join(out)


# ------------------------------------------------------------- characters

def recase(text: str, upper: bool) -> str:
    """Each letter by itself, so that no line changes its length."""
    out = []
    for ch in text:
        new = ch.upper() if upper else ch.lower()
        out.append(new if len(new) == 1 else ch)
    return "".join(out)


def characters(text: str, ip: int = 0) -> str:
    """filset: a set of characters, a-z being a range when both ends are digits, or lower
    case, or upper case, and \\n, \\t and \\\\ as in the cl."""
    out: list[str] = []
    while ip < len(text):
        ch = text[ip]
        nxt = text[ip + 1:ip + 2]
        if ch == "\\":
            value, ip = _cctoc(text, ip)
            out.append(value)
            continue
        ip += 1
        if ch == "-" and out and nxt and any(
                a <= out[-1] <= b and a <= nxt <= b for a, b in ("09", "az", "AZ")):
            first, last = ord(out[-1]), ord(nxt)
            step = 1 if first <= last else -1
            out += [chr(c) for c in range(first + step, last + step, step)]
            ip += 1
        else:
            out.append(ch)
    return "".join(out)


def translit(text: str, from_string: str, to_string: str, delete: bool,
             collapse: bool) -> str:
    """The characters of one set turned into those of another, in the order given (IRAF
    puts both in the order of ASCII, so that ba -> xy makes a an x), or deleted."""
    others = from_string.startswith("^")
    chosen = characters(from_string, 1 if others else 0)
    if delete:
        return "".join(c for c in text if (c in chosen) == others)
    to = characters(to_string)
    end = to[-1]
    table: dict[str, str] = {}
    for k, ch in enumerate(chosen):
        table.setdefault(ch, to[min(k, len(to) - 1)])
    collapse = others or (collapse and bool(chosen))
    out, before = [], None
    for ch in text:
        mapped = (ch not in table) if others else (ch in table)
        new = (end if others else table[ch]) if mapped else ch
        if not (collapse and mapped and new == end and before == end):
            out.append(new)
        before = new
    return "".join(out)


# ------------------------------------------------------------- split

def is_text(head: bytes) -> bool:
    """No NUL and no control character but those of a text."""
    return not any(b < 32 and b not in (7, 8, 9, 10, 12, 13, 27) for b in head)


# ------------------------------------------------------------- urand

@jit
def _uniform(state, count):
    out = np.empty(count, np.float32)
    for k in range(count):
        out[k] = urand(state)
    return out


def uniform(nlines: int, ncols: int, ndigits: int, seed: int, scale: float) -> list[str]:
    state, _ = new_state(seed)
    width = ndigits + 2
    values = _uniform(state, nlines * ncols) * np.float32(scale)
    texts = [iraffmt.printf(float(v), "g", ndigits, width).rjust(width) + " " for v in values]
    return ["".join(texts[k:k + ncols]) for k in range(0, len(texts), ncols)]
