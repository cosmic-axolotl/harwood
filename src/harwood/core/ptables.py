"""ptools' tables: apphot and daophot catalogues as columns, in FITS or ECSV.

IRAF keeps them in the binary tables of STSDAS (.tab), or in FITS when the name says so. Here
they are FITS binary tables with the keywords IRAF writes (TDISP, TNULL, the catalogue's
parameters cut to eight letters, INDEF as 1.6e38), so that IRAF reads them, or ECSV. A .tab
is not read: IRAF's `tcopy x.tab x.fits` makes it a FITS one.

An array of a catalogue is one column per aperture, MAG[1] and MAG[2]. `select` has the
expressions of tselect (evexpr's, where sin takes degrees), and `calc` those of tcalc
(vex's, where it takes radians); Fortran's .lt. and .and. go in both. An expression with an
INDEF in it is INDEF, and selects nothing.

Deliberate differences from IRAF 2.18:

- calc takes the columns of an array, as in mag[1] + 2.5; tcalc refuses the bracket;
- a switch that is on in the catalogue is on in the table: pconvert writes EMISSION = yes
  as false;
- a FITS table can be sorted: tsort stops with a cfitsio error;
- sort and dump stop at a column that is not there, and concat says which files differ.

Translated from IRAF and STSDAS, Copyright (c) 1986 Association of Universities for Research
in Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import advice, evexpr, iraffmt
from .ptools import (
    INDEFI,
    INDEFR,
    CatalogError,
    Keys,
    choose,
    decode_format,
    evaluate,
    quicksort,
)
from .ptools import _typed as typed
from .ptools import records as text_records

f32 = np.float32
KINDS = {"i": np.int32, "r": np.float32, "d": np.float64, "b": bool}
WIDTHS = {"r": 13, "d": 22, "i": 11, "b": 6}


@dataclass
class Column:
    name: str
    kind: str                       # i, r, d, b or s
    data: np.ndarray
    null: np.ndarray
    units: str = ""
    format: str = ""
    length: int = 0                 # of a text one

    def take(self, rows) -> Column:
        return Column(self.name, self.kind, self.data[rows], self.null[rows], self.units,
                      self.format, self.length)

    @property
    def type(self) -> str:
        return {"i": "I", "r": "R", "d": "D", "b": "B"}.get(self.kind, f"CH*{self.length}")


@dataclass
class Table:
    columns: list[Column] = field(default_factory=list)
    #: name, kind (i, r, b or t) and value
    parameters: list[tuple[str, str, object]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.columns[0].data) if self.columns else 0

    def find(self, name: str) -> Column | None:
        return next((c for c in self.columns if c.name.lower() == name.strip().lower()), None)

    def column(self, name: str) -> Column:
        c = self.find(name)
        if c is None:
            advice.fail(f"{name} is not a column of the table",
                        "harwood pdump file '*' --headers shows its names", CatalogError)
        return c

    def take(self, rows) -> Table:
        return Table([c.take(rows) for c in self.columns], list(self.parameters))

    def parameter(self, name: str) -> str:
        return next((str(v) for n, _, v in self.parameters if n == name.upper()[:8]), "")


def empty(kind: str, rows: int, length: int = 0) -> np.ndarray:
    return np.zeros(rows, dtype=f"U{max(length, 1)}" if kind == "s" else KINDS[kind])


# ---------------------------------------------------------------------- the files

_OWN = re.compile(r"(XTENSION|BITPIX|NAXIS\d*|PCOUNT|GCOUNT|TFIELDS|EXTNAME|EXTVER|CHECKSUM|"
                  r"DATASUM|COMMENT|HISTORY|T(TYPE|FORM|UNIT|DISP|NULL|DIM|SCAL|ZERO)\d+)?$")


def is_table(path: str | Path) -> bool:
    """Whether a file is a table these tasks read: FITS with a table in it, or ECSV."""
    try:
        with open(path, "rb") as file:
            start = file.read(80)
    except OSError:
        return False
    if start.startswith(b"# %ECSV"):
        return True
    if not start.startswith(b"SIMPLE  ="):
        return False
    from astropy.io import fits

    try:
        with fits.open(path, memmap=False) as hdus:
            return any(isinstance(h, fits.BinTableHDU) for h in hdus)
    except OSError:
        return False


def read(path: str | Path) -> Table:
    if not is_table(path):
        advice.fail(f"{path} is not a FITS or ECSV table",
                    "make one with pconvert; a .tab of IRAF's, with its tcopy x.tab x.fits",
                    CatalogError)
    with open(path, "rb") as file:
        text = file.read(7) == b"# %ECSV"
    return _read_ecsv(path) if text else _read_fits(path)


def _column(name: str, data, null, units: str = "", form: str = "") -> list[Column]:
    """The columns an array of a file makes: one per element."""
    data, null = np.asarray(data), np.asarray(null, dtype=bool)
    if data.ndim > 1:
        data = data.reshape(len(data), -1)
        null = np.broadcast_to(null.reshape(len(null), -1), data.shape)
        return [c for k in range(data.shape[1])
                for c in _column(f"{name}[{k + 1}]", data[:, k], null[:, k], units, form)]
    what = data.dtype.kind
    if what in "SUO":
        words = np.array([str(v).rstrip() for v in data], dtype=str)
        words = words if len(words) else np.zeros(0, "U1")
        length = max(words.dtype.itemsize // 4, 1)
        return [Column(name, "s", words, null | (words == ""), units, form, length)]
    if what == "b":
        return [Column(name, "b", data.astype(bool), null, units, form)]
    if what in "iu":
        wide = data.dtype.itemsize > 4 and np.abs(data[~null]).max(initial=0) > 2e9
        kind = "d" if wide else "i"
        return [Column(name, kind, np.where(null, 0, data).astype(KINDS[kind]), null, units,
                       form)]
    kind = "r" if data.dtype.itemsize <= 4 else "d"
    with np.errstate(invalid="ignore"):
        null = null | ~np.isfinite(data) | (data >= 1.6e38)
    return [Column(name, kind, np.where(null, 0, data).astype(KINDS[kind]), null, units, form)]


def _display(text: str) -> str:
    """TDISP as an IRAF format: F12.3 is %12.3f."""
    m = re.match(r"\s*([A-Z]+)(\d+)(?:\.(\d+))?", text or "")
    letter = {"A": "s", "I": "d", "F": "f", "E": "e", "G": "g", "D": "g", "L": "b"}.get(
        m[1][0]) if m else None
    if not letter:
        return ""
    return f"%{'-' if letter == 's' else ''}{m[2]}{'.' + m[3] if m[3] else ''}{letter}"


def _read_fits(path) -> Table:
    from astropy.io import fits

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fits.open(path, memmap=False) as hdus:
            hdu = next(h for h in hdus if isinstance(h, fits.BinTableHDU))
            out = Table()
            for k, c in enumerate(hdu.columns):
                data = hdu.data[c.name] if hdu.columns.names.count(c.name) == 1 \
                    else hdu.data.field(k)
                data = np.asarray(data)
                null = np.zeros(data.shape, dtype=bool)
                if c.null is not None and data.dtype.kind in "iu":
                    null = data == c.null
                got = _column(c.name, data, null, c.unit or "", _display(c.disp))
                m = re.fullmatch(r"(\d*)A", c.format)
                if m:
                    got[0].length = int(m[1] or 1)
                out.columns += got
            for card in hdu.header.cards:
                if not _OWN.match(card.keyword):
                    out.parameters.append(_parameter(card.keyword, card.value))
    return out


def _parameter(name: str, value) -> tuple[str, str, object]:
    if isinstance(value, bool | np.bool_):
        return name, "b", bool(value)
    if isinstance(value, int | np.integer):
        return name, "i", int(value)
    if isinstance(value, float | np.floating):
        return name, "r", float(value)
    return name, "t", str(value)


def _read_ecsv(path) -> Table:
    from astropy.table import MaskedColumn
    from astropy.table import Table as Astropy

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = Astropy.read(str(path), format="ascii.ecsv")
    out = Table()
    for name in t.colnames:
        c = t[name]
        mask = np.asarray(c.mask) if isinstance(c, MaskedColumn) else np.zeros(c.shape, bool)
        data = np.asarray(c.filled("" if c.dtype.kind in "SU" else 0)) if \
            isinstance(c, MaskedColumn) else np.asarray(c)
        extra = c.info.meta or {}
        got = _column(name, data, mask, extra.get("units", str(c.unit or "")),
                      extra.get("format", ""))
        if extra.get("length"):
            got[0].length = int(extra["length"])
        out.columns += got
    out.parameters = [_parameter(n, v) for n, v in t.meta.get("parameters") or []]
    return out


def write(path: str | Path, table: Table) -> None:
    if str(path).lower().endswith(".ecsv"):
        _write_ecsv(path, table)
    else:
        _write_fits(path, table)


def _write_fits(path, table: Table) -> None:
    from astropy.io import fits

    columns = []
    for c in table.columns:
        known = decode_format(c.format)
        shown = None
        if known:
            _, across, precision, letter = known
            code = {"f": "F", "g": "G", "d": "I", "s": "A", "b": "L"}[letter]
            shown = f"{code}{across}" + (f".{precision}" if code in "FG" else "")
        if c.kind == "s":
            form, data = f"{max(c.length, 1)}A", np.where(c.null, "", c.data)
        elif c.kind == "i":
            form, data = "J", np.where(c.null, INDEFI, c.data).astype(np.int32)
        elif c.kind == "b":
            form, data = "L", c.data
        else:
            form = "E" if c.kind == "r" else "D"
            data = np.where(c.null, np.nan, c.data).astype(KINDS[c.kind])
        columns.append(fits.Column(name=c.name, format=form, unit=c.units or None, disp=shown,
                                   null=INDEFI if c.kind == "i" else None, array=data))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hdu = fits.BinTableHDU.from_columns(columns, nrows=len(table))
        for name, _, value in table.parameters:
            hdu.header[name] = value
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)


def _write_ecsv(path, table: Table) -> None:
    from astropy.table import MaskedColumn
    from astropy.table import Table as Astropy

    t = Astropy()
    for c in table.columns:
        meta = {"units": c.units, "format": c.format}
        if c.kind == "s":
            meta["length"] = c.length
        t[c.name] = MaskedColumn(c.data, mask=c.null, meta=meta)
    t.meta["parameters"] = [[n, v] for n, _, v in table.parameters]   # in their order
    t.write(str(path), format="ascii.ecsv", overwrite=True)


# ------------------------------------------------------------------------ pconvert

def convert(lines: list[str], fields: str = "*", expression: str = "yes") -> Table:
    """pconvert: a text catalogue's fields as columns, its parameters as keywords."""
    keys, chosen, rows = Keys(), [], []
    for kind, _ in text_records(lines, keys):
        if kind != "record":
            continue
        if not chosen:
            chosen = [(f, e) for f, e in choose(keys, fields) if not f.parameter]
            if not chosen:
                advice.fail(f"'{fields}' names no field of the catalogue",
                            "harwood pdump file '*' --headers shows its names", CatalogError)
            names = [f"{f.name}[{e}]" if len(f.values) > 1 else f.name for f, e in chosen]
        if keys.true(expression):
            rows.append([typed(f, f.at(e)).value for f, e in chosen])
    out = Table()
    for k, (f, _) in enumerate(chosen):
        kind = {"int": "i", "real": "r", "bool": "b", "str": "s"}[f.type]
        data = empty(kind, len(rows), f.width)
        null = np.zeros(len(rows), dtype=bool)
        for i, row in enumerate(rows):
            null[i] = row[k] == {"i": INDEFI, "r": INDEFR, "s": ""}.get(kind)
            if not null[i]:
                data[i] = row[k]
        out.columns.append(Column(names[k], kind, data, null, f.units, f.format, f.width))
    for f in keys.fields:
        if f.parameter:
            kind = {"int": "i", "real": "r", "bool": "b", "str": "t"}[f.type]
            value = typed(f, f.values[0]).value
            if f.type == "str":
                value = f.values[0].strip()
            out.parameters.append((f.name[:8], kind, float(str(value)) if kind == "r"
                                   else value))
    return out


def append(table: Table, new: Table) -> tuple[Table, list[str]]:
    """The rows of a table after another's, in the columns the first one has; the columns of
    the second that have no place there."""
    count, extra = len(table), len(new)
    out = Table([], list(table.parameters))
    for c in table.columns:
        other = new.find(c.name)
        if other is not None and (other.kind == "s") != (c.kind == "s"):
            advice.fail(f"{c.name} is {other.type} in one and {c.type} in the other",
                        "the two have to come from the same kind of catalogue", CatalogError)
        length = max(c.length, other.length if other else 0)
        data, null = empty(c.kind, count + extra, length), np.ones(count + extra, dtype=bool)
        data[:count], null[:count] = c.data, c.null
        if other is not None:
            data[count:], null[count:] = other.data, other.null
        out.columns.append(Column(c.name, c.kind, data, null, c.units, c.format, length))
    return out, [c.name for c in new.columns if table.find(c.name) is None]


def concat(tables: list[Table], names: list[str], keyword: str = "TASK") -> Table:
    """tbconcat: tables of one program, one after the other."""
    if len(tables) < 2:
        advice.fail("there is only one table to join",
                    "give two or more, separated by commas", CatalogError)
    first = tables[0]
    task = first.parameter(keyword)
    for t, name in zip(tables, names, strict=True):
        got = t.parameter(keyword)
        if not got:
            advice.fail(f"{name} is not an apphot or daophot table",
                        "it has to be a file of phot, psf, allstar and the like, untouched",
                        CatalogError)
        if got != task:
            advice.fail(f"{names[0]} is from {task} and {name} is from {got}",
                        "join files of one task; pfmerge joins daophot's of several",
                        CatalogError)
        if len(t.parameters) != len(first.parameters):
            advice.fail(f"{names[0]} has {len(first.parameters)} parameters and {name} "
                        f"has {len(t.parameters)}",
                        "join files made by the same version of a task", CatalogError)
        if len(t.columns) != len(first.columns):
            advice.fail(f"{names[0]} has {len(first.columns)} columns and {name} has "
                        f"{len(t.columns)}",
                        "join files with the same fields: pconvert chooses them",
                        CatalogError)
    out = first
    for t in tables[1:]:
        out, _ = append(out, t)
    return out


# --------------------------------------------------------------------- the choosing

_FORTRAN = {"eq": "==", "ne": "!=", "gt": ">", "ge": ">=", "lt": "<", "le": "<=",
            "and": "&&", "or": "||", "not": "!"}


def fortran(expression: str) -> str:
    """ftnexpr: .lt. and its like as < , outside quotes."""
    parts = re.split(r"""("(?:\\.|[^"])*"|'(?:\\.|[^'])*')""", expression)
    return "".join(p if k % 2 else re.sub(
        r"\.(eq|ne|gt|ge|lt|le|and|or|not)\.", lambda m: _FORTRAN[m[1].lower()], p,
        flags=re.IGNORECASE) for k, p in enumerate(parts))


class _Null(Exception):
    pass


def select(table: Table, expression: str) -> list[int]:
    """tselect: the rows an expression is true for."""
    text = expression.strip()
    if text.lower() in ("yes", ""):
        return list(range(len(table)))
    text = re.sub(r"\b(row|rownum)\s*\(\s*\)", "rownum", fortran(text))
    rows, at = [], 0

    def operand(name: str) -> evexpr.Operand:
        c = table.find(name)
        if c is None:
            if name.lower() in ("row", "rownum"):
                return evexpr.Operand("int", at + 1)
            advice.fail(f"{name} is not a column of the table",
                        "harwood pdump file '*' --headers shows its names", CatalogError)
        if c.null[at]:
            raise _Null
        value = c.data[at]
        if c.kind == "s":
            return evexpr.Operand("str", str(value))
        if c.kind == "b":
            return evexpr.Operand("bool", bool(value))
        if c.kind == "i":
            return evexpr.Operand("int", int(value))
        return evexpr.Operand("real", f32(value))

    for at in range(len(table)):
        try:
            value = evaluate(text, operand)
        except _Null:
            continue
        if value.type != "bool":
            advice.fail(f"'{expression}' is not true or false",
                        "write a comparison, as in mag < 18 or mag != INDEF", CatalogError)
        if value.value:
            rows.append(at)
    return rows


def expand(table: Table, template: str) -> list[Column]:
    """tctexp: the columns a list of names and patterns asks for, in the order asked; a list
    that starts with ~ or ! asks for the others."""
    text = template.strip()
    if not text:
        return list(table.columns)
    negate = text[0] in "~!"
    words = [w for w in re.split(r"[\s,]+", text[1:] if negate else text) if w]
    out: list[Column] = []
    for word in words:
        c = table.find(word.replace("\\", ""))
        if c is None and not re.search(r"(?<!\\)[*?\[{]", word):
            advice.fail(f"{word} is not a column of the table",
                        "harwood pdump file '*' --headers shows its names", CatalogError)
        found = [c] if c is not None else [
            c for c in table.columns if re.fullmatch(_glob(word), c.name, re.IGNORECASE)]
        out += [c for c in found if not any(c is o for o in out)]
    if negate:
        out = [c for c in table.columns if not any(c is o for o in out)]
    return out


def _glob(word: str) -> str:
    out, at = "", 0
    while at < len(word):
        ch = word[at]
        if ch == "\\" and at + 1 < len(word):
            at += 1
            out += re.escape(word[at])
        elif ch == "*":
            out += ".*"
        elif ch == "?":
            out += "."
        elif ch == "[" and "]" in word[at:]:
            end = word.index("]", at)
            out += "[" + word[at + 1:end].replace("\\", "\\\\") + "]"
            at = end
        else:
            out += re.escape(ch)
        at += 1
    return out


def sort(table: Table, names: str, ascend: bool = True) -> Table:
    """tsort: the rows in the order of a column, or of several, the first one first. INDEF
    and empty text come last; descending is the whole order turned round."""
    wanted = expand(table, names)
    if not wanted:
        advice.fail(f"'{names}' names no column of the table",
                    "harwood pdump file '*' --headers shows its names", CatalogError)
    keys = [tuple((bool(c.null[i]), c.data[i] if not c.null[i] else c.data.dtype.type())
                  for c in wanted) for i in range(len(table))]
    order = quicksort(keys, middle=True)
    return table.take(order if ascend else order[::-1])


# ---------------------------------------------------------------------------- tcalc

_TOKEN = re.compile(r"""\s*(?:(?P<number>(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?)
    |(?P<dot>\.(?:eq|ne|gt|ge|lt|le|and|or|not)\.)
    |(?P<name>\$?[A-Za-z_]\w*(?:\[\d+\])?)
    |(?P<op>\*\*|<=|>=|==|!=|&&|\|\||[-+*/(),<>!]))""", re.VERBOSE | re.IGNORECASE)
_ONE = ("abs", "acos", "asin", "atan", "cos", "cosh", "cube", "double", "exp", "int", "log",
        "log10", "nint", "real", "sin", "sinh", "sqr", "sqrt", "tan", "tanh")
_TWO = ("atan2", "dim", "max", "min", "mod", "sign")
_RANK = {"i": 0, "r": 1, "d": 2}
_VEX = {"i": np.int64, "r": np.float32, "d": np.float64}
_MOST = 2.3 * 38                                 # MAX_EXP


class _Vex:
    """tcalc's expressions, on whole columns: i, r or d arithmetic, and one mark per row for
    what cannot be computed."""

    def __init__(self, table: Table, text: str) -> None:
        self.table, self.text = table, text
        self.null = np.zeros(len(table), dtype=bool)
        self.tokens, at = [], 0
        text = re.sub(r"(?<=\d)\.(?=(?:eq|ne|gt|ge|lt|le|and|or|not)\.)", " .",
                      text.split("#")[0].rstrip(), flags=re.IGNORECASE)
        while at < len(text):
            m = _TOKEN.match(text, at)
            if not m:
                advice.fail(f"'{text[at:].strip()[:12]}' is not understood in "
                            f"'{self.text}'",
                            "it takes column names, numbers, + - * / ** and sqrt, log...",
                            CatalogError)
            kind = m.lastgroup
            word = m[kind]
            if kind == "dot":
                kind, word = "op", _FORTRAN[word.strip(".").lower()]
            self.tokens.append((kind, word))
            at = m.end()
        self.at = 0

    def fail(self):
        advice.fail(f"'{self.text}' is not an expression",
                    "check the parentheses and the operators", CatalogError)

    def peek(self) -> str:
        return self.tokens[self.at][1].lower() if self.at < len(self.tokens) else ""

    def take(self, word: str | None = None) -> tuple[str, str]:
        if self.at >= len(self.tokens) or word is not None and self.peek() != word:
            self.fail()
        self.at += 1
        return self.tokens[self.at - 1]

    def run(self):
        out = self.choice()
        if self.at != len(self.tokens):
            self.fail()
        return out

    def choice(self):
        if self.peek() != "if":
            return self.binary(0)
        self.take()
        test = self.binary(0)
        self.take("then")
        yes = self.binary(0)
        self.take("else")
        kind, (a, b) = self.same(yes, self.choice())
        return kind, np.where(test[1].astype(np.int64) != 0, a, b)

    LEVELS = (("||",), ("&&",), ("!",), ("==", "!="), ("<", ">", "<=", ">="), ("+", "-"),
              ("*", "/"))

    def binary(self, level: int):
        if level == len(self.LEVELS):
            return self.unary()
        if self.LEVELS[level] == ("!",):
            if self.peek() == "!":
                self.take()
                value = self.binary(level)
                return "i", (value[1].astype(np.int64) == 0).astype(np.int64)
            return self.binary(level + 1)
        left = self.binary(level + 1)
        while self.peek() in self.LEVELS[level]:
            op = self.take()[1]
            left = self.apply(op, left, self.binary(level + 1))
        return left

    def unary(self):
        if self.peek() == "-":
            self.take()
            kind, value = self.unary()
            return kind, -value
        base = self.primary()
        if self.peek() == "**":
            self.take()
            return self.power(base, self.unary())
        return base

    def primary(self):
        kind, word = self.take()
        if word == "(":
            out = self.binary(0)
            self.take(")")
            return out
        if kind == "number":
            return self.number(word)
        if kind != "name":
            self.fail()
        low = word.lower()
        if self.peek() == "(" and low in _ONE + _TWO:
            self.take("(")
            first = self.binary(0)
            if low in _ONE:
                self.take(")")
                return self.one(low, first)
            self.take(",")
            second = self.binary(0)
            self.take(")")
            return self.two(low, first, second)
        return self.variable(word.lstrip("$"))

    def number(self, word: str):
        value = iraffmt.ctod(word)
        if word.isdigit():
            return "i", np.full(len(self.table), int(word), dtype=np.int64)
        kind = "d" if len(word) > 8 or "d" in word.lower() else "r"
        return kind, np.full(len(self.table), value, dtype=_VEX[kind])

    def variable(self, name: str):
        c = self.table.find(name)
        if c is None:
            if name.lower() in ("rownum", "row"):
                if self.peek() == "(":
                    self.take()
                    self.take(")")
                return "i", np.arange(1, len(self.table) + 1)
            if name.lower() in ("indef", "indefi", "indefr", "indefd"):
                self.null[:] = True
                return "r", np.zeros(len(self.table), np.float32)
            advice.fail(f"{name} is not a column of the table",
                        "harwood pdump file '*' --headers shows its names", CatalogError)
        self.null |= c.null
        if c.kind == "s":
            value = np.array([iraffmt.ctod(v) for v in c.data], dtype=float)
            self.null |= np.isnan(value)
            return "d", np.nan_to_num(value)
        kind = "i" if c.kind == "b" else c.kind
        return kind, c.data.astype(_VEX[kind])

    # ---- the arithmetic
    @staticmethod
    def same(a, b):
        kind = max(a[0], b[0], key=_RANK.__getitem__)
        return kind, (a[1].astype(_VEX[kind]), b[1].astype(_VEX[kind]))

    def apply(self, op: str, left, right):
        if op in ("&&", "||"):
            a, b = left[1].astype(np.int64) != 0, right[1].astype(np.int64) != 0
            return "i", (a & b if op == "&&" else a | b).astype(np.int64)
        kind, (a, b) = self.same(left, right)
        if op in ("==", "!=", "<", ">", "<=", ">="):
            got = {"==": a == b, "!=": a != b, "<": a < b, ">": a > b, "<=": a <= b,
                   ">=": a >= b}[op]
            return "i", got.astype(np.int64)
        if op == "/":
            bad = b == 0 if kind == "i" else np.abs(b) < 1e-20
            self.null |= bad
            b = np.where(bad, 1, b).astype(_VEX[kind])
            return kind, _whole(a, b) if kind == "i" else a / b
        with np.errstate(over="ignore", invalid="ignore"):
            return kind, a + b if op == "+" else a - b if op == "-" else a * b

    def power(self, a, b):
        if b[0] == "i":
            kind, base, n = a[0], a[1].astype(float), b[1]
            bad = (base == 0) & (n < 0)
            self.null |= bad
            with np.errstate(over="ignore"):
                value = np.where(bad, 1.0, base) ** np.where(bad, 1, n)
            return self.kept(kind, np.trunc(value) if kind == "i" else value)
        kind, (x, y) = self.same(a, b)
        bad = x <= 0
        high = y.astype(float) * np.log(np.where(bad, 1, x).astype(float))
        bad |= high > _MOST
        self.null |= bad
        return self.kept(kind, np.exp(np.where(bad, 0, high)))

    def kept(self, kind, value):
        with np.errstate(over="ignore", invalid="ignore"):
            self.null |= ~np.isfinite(value)
            return kind, np.where(np.isfinite(value), value, 0).astype(_VEX[kind])

    def one(self, name: str, a):
        kind, x = a
        if name in ("int", "real", "double"):
            to = {"int": "i", "real": "r", "double": "d"}[name]
            return to, np.trunc(x).astype(np.int64) if to == "i" else x.astype(_VEX[to])
        if name == "abs":
            return kind, np.abs(x)
        if name == "sqr":
            return kind, x * x
        if name == "cube":
            return kind, x * x * x
        if name == "nint":
            return kind, (np.sign(x) * np.floor(np.abs(x) + 0.5)).astype(_VEX[kind])
        kind, x = ("r", x.astype(float)) if kind == "i" else (kind, x.astype(float))
        bad = np.zeros(len(x), dtype=bool)
        if name in ("acos", "asin"):
            bad = np.abs(x) > 1
        elif name in ("exp", "cosh", "sinh"):
            bad = (x if name == "exp" else np.abs(x)) > _MOST
        elif name in ("log", "log10"):
            bad = x <= 0
        elif name == "sqrt":
            bad = x < 0
        self.null |= bad
        function = {"acos": np.arccos, "asin": np.arcsin, "atan": np.arctan}.get(name) \
            or getattr(np, name)
        return self.kept(kind, function(np.where(bad, 1, x)))

    def two(self, name: str, a, b):
        kind, (x, y) = self.same(a, b)
        if name == "atan2":
            kind = "r" if kind == "i" else kind
            return self.kept(kind, np.arctan2(x.astype(float), y.astype(float)))
        if name == "mod":
            self.null |= y == 0
            y = np.where(y == 0, 1, y)
            return self.kept(kind, np.fmod(x, y))
        got = {"dim": lambda: np.maximum(x - y, 0), "max": lambda: np.maximum(x, y),
               "min": lambda: np.minimum(x, y),
               "sign": lambda: np.where(y < 0, -np.abs(x), np.abs(x))}[name]()
        return kind, got.astype(_VEX[kind])


def _whole(a, b):
    q = np.abs(a) // np.abs(b)
    return np.where((a < 0) != (b < 0), -q, q)


_FORMATS = {"r": "%15.7g", "d": "%25.16g", "i": "%11d"}


def calc(table: Table, name: str, expression: str, kind: str = "r", units: str = "",
         form: str = "") -> Table:
    """tcalc: an expression's value in a column, which is made if it is not there."""
    vex = _Vex(table, expression)
    _, value = vex.run()
    old = table.find(name)
    if old is not None and old.kind in "sb":
        advice.fail(f"{old.name} is not a number",
                    "choose a field whose format is a number's", CatalogError)
    to = old.kind if old is not None else kind
    null = vex.null.copy()
    value = np.where(null, 0, value)
    data = np.trunc(value).astype(np.int32) if to == "i" else value.astype(KINDS[to])
    new = Column(old.name if old else name, to, data, null, old.units if old else units,
                 old.format if old else form or _FORMATS[to])
    columns = [new if c is old else c for c in table.columns] if old is not None \
        else [*table.columns, new]
    return Table(columns, list(table.parameters))


# ---------------------------------------------------------------------------- tdump

def _quoted(text: str, trailing: bool = False) -> str:
    """inquotes: quotes round a text that is empty or has blanks in it."""
    kept = text if trailing else text.rstrip(" ")
    if not kept:
        return '""'
    if kept[0] == '"' or not re.search(r'[ \t]|(?<!\\)"', kept):
        return text
    return '"' + re.sub(r'(?<!\\)"', r'\\"', kept) + '"'


def _g(value: float, double: bool = False) -> str:
    return "INDEF" if value >= 1.6e38 else iraffmt.g(value, double)


def dump_columns(columns: list[Column]) -> list[str]:
    """tdump's cdfile: name, type, format and units of each column."""
    return [f"{_quoted(c.name, True):<16s} {c.type:<8s} {c.format:>8s}  {_quoted(c.units)}\n"
            for c in columns]


def dump_parameters(table: Table) -> list[str]:
    """tdump's pfile: keyword, type and value of each parameter."""
    out = []
    for name, kind, value in table.parameters:
        text = _g(value) if kind == "r" else str(int(value)) if kind == "b" else \
            "INDEF" if value == INDEFI else str(value)
        out.append(f"{name:<8s} {kind} {text}\n")
    return out


def _width(c: Column) -> int:
    known = decode_format(c.format)
    return (known[1] if known else c.length) + 2 if c.kind == "s" else WIDTHS[c.kind]


def _cell(c: Column, i: int) -> str:
    if c.kind == "s":
        return _quoted("" if c.null[i] else str(c.data[i])).ljust(_width(c))
    if c.kind == "b":
        return ("yes" if c.data[i] else "no").ljust(6)
    if c.null[i]:
        text = "INDEF"
    elif c.kind == "i":
        text = str(int(c.data[i]))
    elif c.kind == "r":
        text = iraffmt.printf(float(c.data[i]), "g", 7, 13)
    else:
        text = iraffmt.printf(float(c.data[i]), "g", 16, 22, double=True)
    return text.rjust(WIDTHS[c.kind])


def dump_rows(columns: list[Column], rows, page: int = 0) -> list[str]:
    """tdump's datafile: the rows, a line broken before it goes over the page's width."""
    out = []
    for i in rows:
        line = 0
        text = ""
        for c in columns:
            width = _width(c)
            if line > 1:
                if page > 0 and line + width >= page:
                    text, line = text + "\n", 0
                else:
                    text, line = text + " ", line + 1
            text, line = text + _cell(c, i), line + width
        out.append(text + "\n")
    return out
