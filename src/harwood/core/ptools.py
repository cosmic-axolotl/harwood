"""ptools: the text catalogues of apphot and daophot, read and edited as IRAF does.

A catalogue starts with its parameters (#K keyword = value units format), then says how a
record is written: a #N line with the names of the fields of each line of the record, a #U
line with their units and a #F line with their formats. A record may take several lines, each
but the last ended by a backslash; `*\\` says that the line is repeated, once per aperture,
and its fields are arrays: MAG[1], MAG[2]. A field is its format's width of characters, not a
word between blanks, and that is how it is cut here.

`Keys` holds what a record says, `records` goes through a file, and the functions below are
the tx tasks (txtools/): concat, calc, dump, renumber, select, sort. An expression sees the
fields and the parameters by name, abbreviated if one likes.

Deliberate differences from IRAF 2.18:

- a pattern is held against one name. IRAF matches it against the rest of the list of names,
  so that *CENTER gives every field that comes before YCENTER;
- a record with fewer apertures than the one before has INDEF in the others; IRAF keeps the
  numbers of the star before;
- an empty parameter is written "", as in the catalogue. IRAF writes nothing, or the value of
  the parameter after it: GAIN comes out with EPADU's number;
- records can be sorted by a text field, equal ones in the order they were. IRAF's txsort
  then loses most of the records and writes the first line of the header in their place;
- an integer may be put in a real field;
- a field that is not in the file, or an expression that cannot be evaluated, is an error
  that says so. IRAF's txsort and txrenumber leave the file as it was and say nothing.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import advice, evexpr, iraffmt

f32 = np.float32
INDEFR = f32(1.6e38)
INDEFI = -2147483647
SZPAR = 23
BANNER = re.compile(r"#K IRAF")


class CatalogError(ValueError):
    """What IRAF would refuse, or do nothing about."""


# --------------------------------------------------------------------- the fields

@dataclass
class Field:
    """One name of the catalogue: a parameter, or a field of the records."""

    name: str
    units: str = ""
    format: str = f"%-{SZPAR}s"
    type: str = "str"
    width: int = SZPAR
    values: list[str] = field(default_factory=lambda: [""])
    parameter: bool = False
    most: int = 1

    def at(self, element: int) -> str:
        """The text of one element; INDEF for an aperture this record does not have."""
        if element <= len(self.values):
            return self.values[element - 1]
        if element > self.most:
            advice.fail(f"{self.name} has {self.most} values, and no {element}",
                        "the number in brackets is the aperture, from 1", CatalogError)
        return "INDEF"


def decode_format(text: str) -> tuple[str, int, int, str] | None:
    """pt_kyfstr: type, width, precision and letter of an SPP format, if it is one."""
    m = re.match(r"%\s*([+-]?\d+)\.?(\d*)([fgdsb])", text)
    if not m:
        return None
    kind = {"f": "real", "g": "real", "d": "int", "s": "str", "b": "bool"}[m[3]]
    return kind, abs(int(m[1])), int(m[2] or 0), m[3]


def _words(line: str) -> list[str]:
    """The words of a #N, #U or #F line, up to the backslash; quoted ones are one word."""
    out = []
    for m in re.finditer(r'"([^"]*)"|(\S+)', line[2:]):
        word = m[1] if m[1] is not None else m[2]
        if word.startswith("\\") or word == "":
            break
        out.append(word[:SZPAR])
    return out


class Keys:
    """The catalogue's names, and the values of the record being read."""

    def __init__(self) -> None:
        self.fields: list[Field] = []
        self.index: dict[str, int] = {}
        self.lines: list[list[Field]] = []       # the fields of each line of a record
        self._units = self._formats = 0

    # ---- the header
    def header(self, line: str) -> str:
        """Take one line that starts with #; its kind: K, N, U, F, or nothing."""
        kind = line[1:3]
        if kind == "K ":
            self._parameter(line)
        elif kind == "N ":
            row = []
            for word in _words(line):
                if word not in self.index:
                    row.append(self._add(Field(word)))
            self.lines.append(row)
        elif kind == "U ":
            self._units += 1
            for f, word in zip(self._line(self._units), _words(line), strict=False):
                f.units = word
        elif kind == "F ":
            self._formats += 1
            for f, word in zip(self._line(self._formats), _words(line), strict=False):
                self._format(f, word)
        else:
            return ""
        return kind[0]

    def _line(self, number: int) -> list[Field]:
        return self.lines[number - 1] if number <= len(self.lines) else []

    def _add(self, f: Field) -> Field:
        self.index[f.name] = len(self.fields)
        self.fields.append(f)
        return f

    @staticmethod
    def _format(f: Field, text: str) -> None:
        known = decode_format(text)
        if known:
            f.format, f.type, f.width = text, known[0], known[1]
        else:
            f.format, f.type, f.width = f"%-{SZPAR}s", "str", SZPAR

    def _parameter(self, line: str) -> None:
        words = [m[1] if m[1] is not None else m[2]
                 for m in re.finditer(r'"([^"]*)"|(\S+)', line)]
        if len(words) < 6:
            return
        name, value, units, form = words[1][:SZPAR], words[3][:SZPAR], words[4], words[5]
        if name in self.index:
            f = self.fields[self.index[name]]
        else:
            f = self._add(Field(name, units, parameter=True))
            self._format(f, form)
        f.values = [value.ljust(f.width)]

    # ---- a record
    def record(self, lines: list[str]) -> None:
        """pt_mkrec: cut the lines of a record into its fields."""
        for row in self.lines:
            for f in row:
                f.values = []
        number, repeated = 0, 0
        for line in lines:
            again = _repeats(line)
            repeated = repeated + 1 if again else 0
            if repeated <= 1:
                number += 1
            at = 0
            for f in self._line(number):
                f.values.append(line[at:at + f.width].rstrip("\n").ljust(f.width))
                at += f.width
        for row in self.lines:
            for f in row:
                f.values = f.values or [""]
                f.most = max(f.most, len(f.values))

    # ---- names
    def find(self, name: str) -> Field | None:
        """strdic: the field with this name, or the only one it abbreviates."""
        name = name.upper()
        if name in self.index:
            return self.fields[self.index[name]]
        found = [f for f in self.fields if f.name.startswith(name)] if name else []
        return found[0] if len(found) == 1 else None

    def expand(self, template: str) -> list[tuple[Field, str]]:
        """pt_ofnl: the fields a list of names, abbreviations and patterns asks for, each
        with the ranges written after it."""
        out = []
        for m in re.finditer(r"([^\s,\[]*)(\[[^\]]*\]?)?\d*", template):
            if not m[0]:
                continue
            name, ranges = m[1].upper(), (m[2] or "").strip("[]")
            pattern = re.compile(_pattern(name))
            out += [(f, ranges) for f in self.fields if pattern.match(f.name)]
        return out

    # ---- expressions
    def operand(self, text: str) -> evexpr.Operand:
        """pt_getfield: a field's value for an expression."""
        name, _, rest = text.upper().partition("[")
        f = self.find(name)
        if f is None:
            advice.fail(f"{text} is not in the catalogue",
                        "harwood pdump file '*' --headers shows its names", CatalogError)
        ranges = rest.rstrip("]") or (f"1-{len(f.values)}" if len(f.values) > 1 else "1")
        elements = decode_ranges(ranges)
        if len(elements) != 1:
            advice.fail(f"{f.name} has {len(f.values)} values: "
                        f"say which one, as in {f.name}[1]",
                        "write the number of the aperture in brackets", CatalogError)
        return _typed(f, f.at(elements[0]))

    def evaluate(self, expression: str) -> evexpr.Operand:
        return evaluate(expression, self.operand)

    def true(self, expression: str) -> bool:
        """Whether an expression selects the record."""
        if expression.strip().lower() == "yes":
            return True
        value = self.evaluate(expression)
        if value.type != "bool":
            advice.fail(f"'{expression}' is not true or false",
                        "write a comparison, as in mag < 18 or mag != INDEF", CatalogError)
        return bool(value.value)


def evaluate(expression: str, operand) -> evexpr.Operand:
    """evexpr, saying what the expression was when it fails."""
    try:
        return evexpr.evaluate(expression, operand)
    except evexpr.ExprError as error:
        advice.fail(f"'{expression}' cannot be evaluated: {error}",
                    "check its operators, and put text in quotes", CatalogError)


def _repeats(line: str) -> bool:
    text = line.rstrip("\n")
    return len(text) > 1 and text[-2] == "*"


def _pattern(name: str) -> str:
    """An IRAF pattern: * is any text, ? one character, and the rest need not follow."""
    return "".join(".*" if c == "*" else "." if c == "?" else re.escape(c) for c in name)


def _typed(f: Field, text: str) -> evexpr.Operand:
    if f.type == "bool":
        return evexpr.Operand("bool", "yes" in text)
    if f.type == "str":
        return evexpr.Operand("str", (text.split() or [""])[0])
    number = None if text.lstrip().startswith("INDEF") else iraffmt.ctod(text)
    if f.type == "int":
        return evexpr.Operand("int", INDEFI if number is None else int(number))
    return evexpr.Operand("real", INDEFR if number is None else f32(number))


def decode_ranges(text: str, last: int = 32767) -> list[int]:
    """decode_ranges: '1-3,7' and '1-9x2', in order, each number once."""
    out: set[int] = set()
    text = text.strip()
    if text in ("", "-", "*"):
        return list(range(1, last + 1))
    for part in re.split(r"[\s,]+", text):
        m = re.fullmatch(r"(\d*)(?:([-:])(\d*))?(?:x(\d+))?", part)
        if not part or not m:
            advice.fail(f"'{text}' is not a list of numbers",
                        "write it as 1-3,7 or 1-9x2", CatalogError)
        first = int(m[1] or 1)
        end = first if not m[2] and not m[4] else int(m[3] or last)
        first, end = min(first, end), max(first, end)
        out.update(range(first, min(end, last) + 1, max(int(m[4] or 1), 1)))
    return sorted(out)


# ------------------------------------------------------------------------ the file

def read_lines(path: str | Path) -> list[str]:
    text = Path(path).read_text(encoding="utf-8", errors="surrogateescape")
    lines = text.splitlines(keepends=True) if "\r" not in text else \
        [s + "\n" for s in text.splitlines()]
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return lines


def write_lines(path: str | Path, lines) -> None:
    with open(path, "w", encoding="utf-8", errors="surrogateescape", newline="\n") as file:
        file.writelines(lines)


def is_text_catalogue(path: str | Path) -> bool:
    """istable's test: the first line is apphot's or daophot's."""
    try:
        with open(path, encoding="utf-8") as file:
            return bool(BANNER.match(file.readline()))
    except (OSError, UnicodeDecodeError):
        return False


def records(lines: list[str], keys: Keys) -> Iterator[tuple[str, list[str]]]:
    """Go through a catalogue: ('K' 'N' 'U' 'F' or '', [line]) for the lines that start with
    # and the blank ones, and ('record', lines) with the record already in `keys`."""
    pending: list[str] = []
    for line in lines:
        if line.startswith("#"):
            yield keys.header(line), [line]
        elif line == "\n":
            yield "", [line]
        else:
            pending.append(line)
            if not line.rstrip("\n").endswith("\\"):
                keys.record(pending)
                yield "record", pending
                pending = []


# ----------------------------------------------------------------------- the tasks

def task_name(path: str | Path, keyword: str = "TASK") -> str:
    """pt_gtaskname: the program that wrote a catalogue."""
    for line in read_lines(path):
        if not line.startswith("#"):
            break
        if line.startswith("#K ") and keyword in line:
            words = line[line.index(keyword) + len(keyword):].split()
            return words[1] if len(words) > 1 else ""
    return ""


def concat(paths, keyword: str = "TASK") -> list[str]:
    """txconcat: the catalogues one after the other, headers included."""
    if len(paths) < 2:
        advice.fail("there is only one catalogue to join",
                    "give two or more, separated by commas", CatalogError)
    first = ""
    for path in paths:
        name = task_name(path, keyword)
        if not name:
            advice.fail(f"{path} is not an apphot or daophot catalogue",
                        "it has to be a file of phot, psf, allstar and the like, untouched",
                        CatalogError)
        if first and name != first:
            advice.fail(f"{paths[0]} is from {first} and {path} is from {name}",
                        "join files of one task; pfmerge joins daophot's of several",
                        CatalogError)
        first = first or name
    return [line for path in paths for line in read_lines(path)]


def _split(name: str) -> tuple[str, int]:
    """pt_kid: MAG[2] is MAG and 2."""
    root, _, rest = name.partition("[")
    m = re.match(r"\s*(\d+)", rest)
    return root.strip().upper(), int(m[1]) if m else 1


def _wanted(keys: Keys, name: str) -> tuple[Field, int]:
    root, element = _split(name)
    f = keys.find(root)
    if f is None:
        advice.fail(f"{name} is not in the catalogue",
                    "harwood pdump file '*' --headers shows its names", CatalogError)
    return f, element


def _place(keys: Keys, lines: list[str], wanted: Field,
           element: int) -> tuple[int, int] | None:
    """The line of a record and the character where a field's element starts."""
    number, repeated = 0, 0
    for i, line in enumerate(lines):
        again = _repeats(line)
        repeated = repeated + 1 if again else 0
        if repeated <= 1:
            number += 1
        at = 0
        for f in keys._line(number):
            if f is wanted and element == max(repeated, 1):
                return i, at
            at += f.width
    return None


def _put(lines: list[str], where: tuple[int, int], width: int, text: str) -> list[str]:
    i, at = where
    line = lines[i].rstrip("\n").ljust(at + width)
    return lines[:i] + [line[:at] + text[:width].ljust(width) + line[at + width:] + "\n"] \
        + lines[i + 1:]


def calc(lines: list[str], name: str, expression: str) -> tuple[list[str], int]:
    """txcalc: put an expression's value in a field of every record."""
    keys, out, count = Keys(), [], 0
    for kind, block in records(lines, keys):
        if kind == "record":
            f, element = _wanted(keys, name)
            if f.type not in ("int", "real"):
                advice.fail(f"{f.name} is not a number",
                            "choose a field whose format is a number's", CatalogError)
            value = keys.evaluate(expression)
            if f.type == "real" and value.type == "int":
                value = evexpr.Operand("real", INDEFR if value.value == INDEFI
                                       else f32(value.value))
            if value.type != f.type:
                advice.fail(f"{f.name} is {_KIND[f.type]} and '{expression}' is "
                            f"{_KIND[value.type]}",
                            "int(...) and real(...) change the kind of a value", CatalogError)
            where = _place(keys, block, f, element)
            if where:
                block = _put(block, where, f.width, show(f.format, value.value))
            count += 1
        out += block
    return out, count


_KIND = {"int": "an integer", "real": "a real number", "bool": "true or false", "str": "text"}


def show(form: str, value) -> str:
    """A value in a catalogue's format, as SPP prints it."""
    kind, width, precision, letter = decode_format(form) or ("str", SZPAR, 0, "s")
    left = "-" in form
    if kind == "real":
        given = "." in form
        text = "INDEF" if value == INDEFR else iraffmt.printf(
            float(value), letter, precision if given else None, width)
    elif kind == "int":
        text = "INDEF" if value == INDEFI else str(int(value))
    elif kind == "bool":
        text = "yes" if value else "no"
    else:
        text = str(value)
    return text.ljust(width) if left else text.rjust(width)


def renumber(lines: list[str], offset: int = 0, name: str = "ID") -> tuple[list[str], int]:
    """txrenumber: the records numbered from offset + 1 on, in the order they are in."""
    keys, out, count = Keys(), [], 0
    for kind, block in records(lines, keys):
        if kind == "record":
            f, element = _wanted(keys, name)
            if f.type != "int":
                advice.fail(f"{f.name} is not an integer",
                            "--id names the field to number; it is an integer one, as ID",
                            CatalogError)
            count += 1
            where = _place(keys, block, f, 1)
            if where:
                block = _put(block, where, f.width, str(count + offset))
        out += block
    return out, count


def select(lines: list[str], expression: str) -> tuple[list[str], int, int]:
    """txselect: the header and the records an expression is true for; how many there were
    and how many were kept."""
    keys, out, count, kept = Keys(), [], 0, 0
    for kind, block in records(lines, keys):
        if kind == "record":
            count += 1
            if not keys.true(expression):
                continue
            kept += 1
        out += block
    return out, count, kept


def sort(lines: list[str], name: str, ascend: bool = True) -> tuple[list[str], int]:
    """txsort: the header, and the records in the order of a field. INDEF is the largest
    number, and equal values come out in the order IRAF's quicksort leaves them."""
    keys, out, blocks, values, f = Keys(), [], [], [], None
    for kind, block in records(lines, keys):
        if kind == "record":
            f, element = _wanted(keys, name)
            blocks.append(block)
            values.append(_sortable(f, f.at(element)))
        elif kind != "K" or not blocks:
            out += block
    if not blocks:
        return out, 0
    order = sorted(range(len(values)), key=values.__getitem__) if f.type == "str" \
        else quicksort(values)
    if not ascend:
        order = order[::-1]
    for i in order:
        out += blocks[i]
    return out, len(blocks)


def _sortable(f: Field, text: str):
    if f.type == "bool":
        return text.strip()[:1] in ("y", "Y")
    return _typed(f, text).value


def quicksort(data, middle: bool = False) -> list[int]:
    """pt_qsort: the order of the values, ties as IRAF leaves them; the tables' sort takes
    the `middle` one as pivot."""
    b = list(range(len(data)))
    stack = [(0, len(b) - 1)]
    while stack:
        low, high = stack.pop()
        if low >= high:
            continue
        i, j = low - 1, high
        if middle:
            k = (low + high) // 2           # IRAF's (lv + uv) / 2, counted from 0
            b[j], b[k] = b[k], b[j]
        pivot = data[b[j]]
        while i < j:
            i += 1
            while data[b[i]] < pivot:
                i += 1
            j -= 1
            while j > i and not data[b[j]] <= pivot:
                j -= 1
            if i < j:
                b[i], b[j] = b[j], b[i]
        b[i], b[high] = b[high], b[i]
        if i - low < high - i:
            stack += [(i + 1, high), (low, i - 1)]
        else:
            stack += [(low, i - 1), (i + 1, high)]
    return b


# -------------------------------------------------------------------------- txdump

def choose(keys: Keys, fields: str) -> list[tuple[Field, int]]:
    """pt_choose: the fields asked for, one by one, arrays taken apart."""
    out = []
    for f, ranges in keys.expand(fields):
        count = len(f.values)
        if count == 1:
            out.append((f, 1))
            continue
        for element in decode_ranges(ranges or f"1-{count}"):
            if element < 1 or element > count:
                break
            out.append((f, element))
    return out


def dump(lines: list[str], fields: str, expression: str = "yes", headers: bool = False,
         parameters: bool = True) -> list[str]:
    """txdump: the chosen fields of the records an expression is true for, two blanks
    between them; with headers, in the catalogue's own format."""
    keys, out, first = Keys(), [], True
    chosen: list[tuple[Field, int]] = []
    for kind, block in records(lines, keys):
        if kind == "record":
            if first:
                chosen = choose(keys, fields)
                if not chosen:
                    advice.fail(f"'{fields}' names no field of the catalogue",
                                "harwood pdump file '*' --headers shows its names",
                                CatalogError)
            wanted = keys.true(expression)
            if first and headers:
                out += _names(keys, chosen) + ["#\n"]
            first = False
            if wanted:
                out.append(_row(chosen, headers))
        elif headers and parameters:
            count = len(keys.lines)
            if kind == "K" or (block[0] != "\n" and not kind and (
                    not count or count != keys._units or count != keys._formats)):
                out += block
    return out


def _row(chosen, headers: bool) -> str:
    texts = []
    for f, element in chosen:
        text = f.at(element)
        if headers:
            texts.append(text.lstrip(" ").ljust(f.width))
        else:
            texts.append((text.split() or ['""'])[0])
    return "   " + "".join(texts) + "\n" if headers else "  ".join(texts) + "\n"


def _names(keys: Keys, chosen) -> list[str]:
    """pt_fnstr, pt_fustr, pt_ffstr: the #N, #U and #F lines of a dump."""
    names = units = forms = ""
    for f, element in chosen:
        text = f.name + str(element).ljust(f.width) if len(f.values) > 1 \
            else f.name.ljust(f.width)[:f.width]
        names = names[:_at(names, chosen, f, element)] + text
        units += f.units.ljust(f.width)[:f.width]
        forms += f.format.ljust(f.width)[:f.width]
    width = chosen[0][0].width
    known = decode_format(chosen[0][0].format)
    if known:
        kind, across, precision, letter = known
        text = f"{-(across + 3)}.{precision}{letter}" if kind == "real" \
            else f"{-(across + 3)}{letter}"
        forms = "%" + text.ljust(width - 1)[:width - 1] + forms[width:]
    room = sum(f.width + 2 for f, _ in chosen) + 4 - 3
    return [f"#N {names[:room]}\n", f"#U {units[:room]}\n", f"#F {forms[:room]}\n"]


def _at(names: str, chosen, wanted: Field, element: int) -> int:
    at = 0
    for f, e in chosen:
        if f is wanted and e == element:
            return at
        at += f.width
    return at
