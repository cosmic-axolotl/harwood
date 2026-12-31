"""The text of IRAF's lists package: a list's numbers and their averages, a linear
transformation of two of its columns, its words, tokens and tables.

From iraf-community 2.18: pkg/lists/{average.cl,raverage.cl,lintran.x,table.x,tokens.x,
words.x}, pkg/system/sort.x and sys/fmtio/{ctowrd,cctoc,ctocc,ctotok,strtbl}.x. See
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from fractions import Fraction

from . import evexpr, iraffmt
from .ccget import _class

INDEF = 1.6e308
#: One part in this many between IRAF's sums and the exact ones is too much.
_TRUST = 1e-6

# ------------------------------------------------------------- numbers


def cl_real(value: float | None) -> str:
    """A real as IRAF's cl prints it: fourteen digits."""
    if value is None:
        return "INDEF"
    text = iraffmt.printf(value, "g", 14, double=True)
    return iraffmt.printf(value, "e", 14, double=True) if "E" in text else text


def _full(value: float | None) -> str:
    return "INDEF" if value is None else iraffmt.g(value, double=True)


def leading(line: str, count: int) -> list[float]:
    """scan: the numbers a line begins with, no more than count of them. INDEF is one."""
    values: list[float] = []
    for word in line.split()[:count]:
        value = iraffmt.ctod(word)
        if value is None:
            break
        values.append(value)
    return values


class Sample:
    """average.cl's sums, in double precision as IRAF has them, and exact: a small scatter
    about a large mean is lost in the first."""

    def __init__(self, n: int = 0, sums=(0.0, 0.0), exact=(0, 0)):
        self.n, self.sums = n, list(sums)
        self.exact = [Fraction(v) for v in exact]

    def add(self, value: float, sign: int = 1) -> None:
        self.n += sign
        self.sums[0] += sign * value
        self.sums[1] += sign * value * value
        exact = Fraction(value)
        self.exact[0] += sign * exact
        self.exact[1] += sign * exact * exact

    def result(self) -> tuple[float | None, float | None]:
        """The mean and the sigma: None where IRAF says INDEF."""
        n = self.n
        if n <= 0:
            return None, None
        if n == 1:
            return _trusted(self.sums[0], self.exact[0]), None
        s, q = self.sums
        variance = (n * q - s * s) / (n * (n - 1))
        exact = (n * self.exact[1] - self.exact[0] ** 2) / (n * (n - 1))
        return (_trusted(s / n, self.exact[0] / n),
                _trusted(math.sqrt(max(variance, 0.0)), max(exact, 0), root=True))


def _trusted(iraf: float, exact, root: bool = False) -> float:
    """IRAF's number, or the exact one where rounding has spoiled it."""
    true = math.sqrt(exact) if root else float(exact)
    return iraf if abs(iraf - true) <= _TRUST * abs(true) else true


def running(xs: list[float], ys: list[float], window: int, nsig: float) -> list[list[float]]:
    """raverage: the mean x, the mean y, its sigma and how many, for each window."""
    count = len(xs)
    if not count:
        return []
    n = min(window, count)
    sums = [0.0, 0.0, 0.0]
    exact = [Fraction(0)] * 3
    fx, fy = [Fraction(x) for x in xs], [Fraction(y) for y in ys]
    for k in range(n):
        for i, (a, b) in enumerate(((xs[k], fx[k]), (ys[k], fy[k]),
                                    (ys[k] * ys[k], fy[k] * fy[k]))):
            sums[i] += a
            exact[i] += b
    rows = []
    for end in range(n, count + 1):
        variance = (n * sums[2] - sums[1] * sums[1]) / (n * max(1, n - 1))
        true = (n * exact[2] - exact[1] ** 2) / (n * max(1, n - 1))
        sigma = _trusted(math.sqrt(max(0.0, variance)), max(true, 0), root=True)
        xavg = _trusted(sums[0] / n, exact[0] / n)
        yavg = _trusted(sums[1] / n, exact[1] / n)
        rows.append([xavg, yavg, sigma, n]
                    + ([yavg - nsig * sigma, yavg + nsig * sigma] if nsig > 0 else []))
        if end == count:
            break
        old = end - n
        sums[0] += xs[end] - xs[old]
        sums[1] += ys[end] - ys[old]
        sums[2] += ys[end] * ys[end] - ys[old] * ys[old]
        exact[0] += fx[end] - fx[old]
        exact[1] += fy[end] - fy[old]
        exact[2] += fy[end] ** 2 - fy[old] ** 2
    return rows


def running_lines(rows: list[list[float]]) -> list[str]:
    return [" ".join(str(v) if k == 3 else _full(v) for k, v in enumerate(row))
            for row in rows]


def by_first(lines: list[str]) -> list[str]:
    """sort.x on the first column as numbers: its quicksort, for lines that tie come out in
    the order it leaves them."""
    texts = [line.lstrip(" \t") for line in lines if line]
    keys = []
    for text in texts:
        number = _lexical(text)
        keys.append((None if number is None else number[0], text))

    def compare(a, b) -> int:
        if a[0] is None or b[0] is None:
            return (a[1] > b[1]) - (a[1] < b[1])
        return (a[0] > b[0]) - (a[0] < b[0])

    order = list(range(len(texts)))
    if len(order) > 20000:              # IRAF's would be of runs, merged
        from functools import cmp_to_key

        return [texts[k] for k in sorted(order, key=cmp_to_key(
            lambda a, b: compare(keys[a], keys[b])))]
    stack = [(0, len(order) - 1)]
    while stack:
        low, high = stack.pop()
        if low >= high:
            continue
        middle = (low + 1 + high + 1) // 2 - 1
        order[high], order[middle] = order[middle], order[high]
        pivot = keys[order[high]]
        i, j = low - 1, high
        while i < j:
            i += 1
            while compare(keys[order[i]], pivot) < 0:
                i += 1
            j -= 1
            while j > i and compare(keys[order[j]], pivot) > 0:
                j -= 1
            if i < j:
                order[i], order[j] = order[j], order[i]
        order[i], order[high] = order[high], order[i]
        stack += [(low, i - 1), (i + 1, high)]
    return [texts[k] for k in order]


# ------------------------------------------------------------- lintran


def _lexical(text: str) -> tuple[float, int] | None:
    """gctod: the number text begins with, and its length."""
    kind, length = evexpr.lexnum(text)
    if kind == evexpr.NON or not length:
        return None
    word = text.lstrip(" \t")[:length]
    if word == "INDEF":
        return INDEF, length
    if kind == evexpr.OCT:
        return float(int(word.rstrip("bB"), 8)), length
    if kind == evexpr.HEX:
        return float(int(word.rstrip("xX"), 16)), length
    value = iraffmt.ctod(word)
    return None if value is None else (value, length)


def pieces(line: str) -> list[str]:
    """lt_find_fields: the line cut where each word ends, every piece with the blanks before
    its word."""
    cuts, inside = [0], False
    for k, ch in enumerate(line):
        if ch not in " \t":
            inside = True
        elif inside:
            inside = False
            cuts.append(k)
    return [line[a:b] for a, b in zip(cuts, [*cuts[1:], len(line)], strict=True)]


class Linear:
    """lintran's transformation: from an origin, scaled, turned, to another origin.

    IRAF has the degrees in a radian in single precision, 57.29578, and turns by 1e-8 less
    than it is told: 0.002 at 100 000 pixels."""

    DEGREES = 180.0 / math.pi

    def __init__(self, x1=0.0, y1=0.0, xscale=1.0, yscale=1.0, angle=0.0, x2=0.0, y2=0.0,
                 radians=False):
        self.start, self.scale, self.end = (x1, y1), (xscale, yscale), (x2, y2)
        self.theta = angle if radians else angle / self.DEGREES
        self.cos, self.sin = math.cos(self.theta), math.sin(self.theta)

    def __call__(self, x: float, y: float) -> tuple[float, float]:
        known = x != INDEF, y != INDEF
        if self.theta != 0 and not all(known):
            return INDEF, INDEF
        xt, yt = x - self.start[0], y - self.start[1]
        if self.theta == 0:
            return (xt * self.scale[0] + self.end[0] if known[0] else INDEF,
                    yt * self.scale[1] + self.end[1] if known[1] else INDEF)
        xt, yt = xt * self.scale[0], yt * self.scale[1]
        return (xt * self.cos - yt * self.sin + self.end[0],
                xt * self.sin + yt * self.cos + self.end[1])


def _field(value: float, piece: str, digits: int) -> str:
    """lt_format_field, but a number longer than its field is written whole."""
    if value == INDEF:
        return "INDEF".rjust(len(piece))
    word = piece.strip()
    figures = 0 if word == "INDEF" else sum(ch.isdigit() for ch in word)
    text = iraffmt.printf(value, "g", max(digits, figures), double=True)
    return text.rjust(len(piece))


def transformed(line: str, xfield: int, yfield: int, digits: int,
                move: Linear) -> tuple[str, str]:
    """A line with its two columns transformed, and "" or why it is as it was: "fields",
    "x" or "y"."""
    line = line.expandtabs(8)
    parts = pieces(line)
    if max(xfield, yfield) > len(parts):
        return line, "fields"
    values = []
    for name, k in (("x", xfield), ("y", yfield)):
        found = _lexical(parts[k - 1])
        if found is None:
            return line, name
        values.append(found[0])
    x, y = move(*values)
    out = ""
    for k, piece in enumerate(parts, 1):
        field = _field(x, piece, digits) if k == xfield else \
            _field(y, piece, digits) if k == yfield else piece
        if k > 1 and field[:1] not in (" ", ""):
            out += " "
        out += field
    return out, ""


# --------------------------------------------------- words and tokens

_ESCAPES = dict(zip("ntfr'\"\\", "\n\t\f\r'\"\\", strict=True))
_CONTROLS = {v: k for k, v in _ESCAPES.items()}


def _cctoc(s: str, ip: int) -> tuple[str, int]:
    """cctoc: a character constant, and where it ends."""
    tick = s[ip:ip + 1] == "'"
    ip += tick
    value = "'"
    if s[ip:ip + 1] == "\\" and ip + 1 < len(s):
        ip += 1
        if s[ip] in _ESCAPES:
            value = _ESCAPES[s[ip]]
            ip += 1
        elif s[ip].isdigit():
            end = ip
            while end < len(s) and s[end] in "01234567":
                end += 1
            value = chr(int(s[ip:end] or "0", 8))
            ip = max(end, ip + 1)
        elif tick:
            value = s[ip]
            ip += 1
        else:
            value = "\\"
    elif ip < len(s):
        value = s[ip]
        ip += 1
    if tick and s[ip:ip + 1] == "'":
        ip += 1
    return value, ip


def word(s: str, ip: int) -> tuple[str | None, int]:
    """ctowrd: the next word, or what is in quotes, the escapes undone; None at the end."""
    while ip < len(s) and s[ip] in " \t":
        ip += 1
    if ip >= len(s):
        return None, ip
    out = []
    if s[ip] in "\"'":
        quote = s[ip]
        ip += 1
        while ip < len(s):
            ch = s[ip]
            if ch == "\\" and s[ip + 1:ip + 2] == quote:
                out.append(quote)
                ip += 2
            elif ch == "\\":
                ch, ip = _cctoc(s, ip)
                out.append(ch)
            else:
                ip += 1
                if ch == quote:
                    break
                out.append(ch)
    else:
        while ip < len(s) and s[ip] not in " \t":
            ch, ip = _cctoc(s, ip) if s[ip] == "\\" else (s[ip], ip + 1)
            out.append(ch)
    return "".join(out), ip


def words(line: str) -> list[str]:
    out, ip = [], 0
    while True:
        found, ip = word(line, ip)
        if found is None:
            return out
        out.append(found)


def _printable(text: str) -> str:
    """ctocc of each character."""
    out = ""
    for ch in text:
        code = ord(ch)
        if ch in _CONTROLS and code < 32:
            out += "\\" + _CONTROLS[ch]
        elif code < 32:
            out += "^" + chr(code + 64)
        elif code == 127:
            out += "\\177"
        else:
            out += ch
    return out


def token(s: str, ip: int) -> tuple[str | None, str, int]:
    """ctotok on a line without its newline: "string" or another kind, the text, and where it
    ends; the kind is None at the end of the line."""
    while ip < len(s) and s[ip] in " \t":
        ip += 1
    if ip >= len(s):
        return None, "", ip
    ch, start = s[ip], ip
    if ch < " ":
        while ip < len(s) and s[ip] <= " ":
            ip += 1
        return "unknown", s[start:ip], ip
    if ch == '"':
        text, ip = word(s, ip)
        return "string", text or "", ip
    if ch in "'\\":
        _, ip = _cctoc(s, ip)
        return "character", s[start:ip], ip
    kind, length = evexpr.lexnum(s, ip)
    if kind != evexpr.NON:
        return "number", s[ip:ip + length], ip + length
    which = _class(ch)
    if which == 4:
        return "punctuation", ch, ip + 1
    if which == 1 and not ch.isalpha():
        which = 3
    ip += 1
    while ip < len(s) and s[ip] > " " and _class(s[ip]) == which:
        ip += 1
    return "word", s[start:ip], ip


def tokens(lines: list[str], begin: str, end: str, newlines: bool) -> tuple[list[str], bool]:
    """The tokens of a file, without what is between begin and end, and whether the last
    comment was left open. begin "" keeps the comments."""
    out: list[str] = []
    comment, blank = False, False       # blank: the last token was a newline
    for line in lines:
        ip = 0
        while True:
            if comment:                 # looked for as text: a comment has loose quotes
                at = line.find(end, ip) if end != "eol" else -1
                if at < 0:
                    break
                ip, comment = at + len(end), False
            kind, text, ip = token(line, ip)
            if kind is None:
                break
            if begin and kind != "string" and (
                    text == begin or (begin == "#" and text.startswith("#"))):
                comment = True
                continue
            out.append(f'"{_printable(text)}"' if kind == "string" else text)
            blank = False
        if end == "eol":
            comment = False
        if not comment:
            if newlines and not blank:
                out.append("")
            blank = True
    return out, comment


# --------------------------------------------------------------- table


def table(texts: list[str], first: int, last: int, longest: int, columns: int) -> list[str]:
    """strtbl: the texts down each column, and then the next."""
    if not texts:
        return []
    widest = min(max(len(t) for t in texts), longest)
    across = last - first + 1
    ncol = max(1, across // (widest + 2))
    if columns > 0:
        ncol = min(ncol, columns)
    step = across // ncol
    nrow = (len(texts) + ncol - 1) // ncol
    out = []
    for row in range(nrow):
        line = " " * (first - 1)
        for k in range(ncol):
            at = row + k * nrow
            if at >= len(texts):
                continue
            text = texts[at][:widest]
            line += text if k == ncol - 1 else text + " " * max(2, step - len(text))
        out.append(line)
    return out
