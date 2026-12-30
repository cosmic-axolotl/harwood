"""The calculators of astutil: astcalc's variables, asthedit's header, their functions.

An expression goes through evvexpr (core/evvexpr.py); here are the functions of the
sky and of input and output that IRAF adds to it, the variables, the header read and
edited with IRAF's types, and the loop over commands, images and the lines of a table.

What decides the numbers: a variable keeps a real as a double, so what is read back is
the double of a single; a header's -3 is a real, because IMIO calls an integer only
what is all digits; a string is a number only where a function asks for one.

Not repeated: $D of astcalc with the day and the month exchanged, a logical keyword
that cannot be read, a # between quotes taken for a comment, and a variable name longer
than eight characters that asthedit cuts from the second image on.

From iraf-community 2.18: noao/astutil/t_astcalc.x, t_asthedit.x, astfunc.x,
sys/fmtio/fprfmt.x, parg.x, sys/imio/db. See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Iterable

import numpy as np

from . import advice, asttools, evexpr, evvexpr, iraffmt
from .evvexpr import BOOL, CHAR, DOUBLE, INT, LONG, REAL, SHORT, ExprError, Op, scalar

SZ_LINE = 1023
INDEFI = -2147483647
_ESCAPES = {"n": "\n", "t": "\t", "f": "\f", "r": "\r", "'": "'", '"': '"', "\\": "\\"}


# ------------------------------------------------------------------ printf

_SPEC = re.compile(r"%(-?)(0(?=[\d*]))?(\*|\d+)?(?:\.(\*|-?\d*))?(.)", re.S)


def _unescaped(text: str, at: int) -> tuple[str, int]:
    """cctoc after a backslash: the character, and where to go on."""
    after = text[at + 1:at + 2]
    if after in _ESCAPES and after:
        return _ESCAPES[after], at + 2
    octal = re.match(r"[0-7]+", text[at + 1:])
    if octal:
        return chr(int(octal[0], 8) & 0xFF), at + 1 + octal.end()
    return "\\", at + 1


def _digits(value: int, radix: int) -> str:
    """gltoc with a negative radix: unsigned, the digits over 9 in capitals."""
    value &= 0xFFFFFFFFFFFFFFFF
    out = ""
    while True:
        value, rest = divmod(value, radix)
        out = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"[rest] + out
        if not value:
            return out


def _number(o: Op, kind: str, decpl: int | None, width: int | None, radix: int) -> str:
    """pargg: a number in a format, whatever the two are."""
    value = float(o.value)
    double = o.type == DOUBLE
    integer = o.type in (INT, SHORT, LONG, BOOL)
    undefined = (value == INDEFI if integer else
                 value == (evvexpr.INDEFD if double else float(evvexpr.INDEFR))
                 or math.isnan(value))
    if kind == "s":
        kind = "d" if integer else "g"
    if undefined:
        return "INDEF"
    if kind == "b":
        return "YES" if int(value) else "NO"
    if kind == "c":
        ch = chr(int(math.floor(value + 0.5)) & 0xFF)
        back = {v: k for k, v in _ESCAPES.items()}
        return ch if ch.isprintable() else "\\" + back[ch] if ch in back else \
            "^" + chr(ord(ch) + 64) if ord(ch) < 32 else f"\\{ord(ch):03o}"
    if kind == "d":
        return str(int(value))
    if kind in "oxur":
        return _digits(int(value), {"o": 8, "x": 16, "u": 10}.get(kind, radix))
    size = iraffmt.SZ_OBUF if width is None else width
    if kind in "hHmM":
        places = 1 if decpl is None else decpl
        while True:
            text = iraffmt.dtoc(value, places, kind, size + 1)
            places -= 1
            if len(text) <= size or places <= 0:
                return text
    if kind in "feg":
        if kind == "f" and decpl == 0:
            return iraffmt.dtoc3(value, 0, "f")
        return iraffmt.printf(value, kind, decpl, width, double=double)
    return iraffmt.printf(value, "g", decpl, width, double=double)


def formatted(template: str, args: list[Op]) -> tuple[str, bool]:
    """printf: the text, and whether there was an argument for every format in it. What
    is left over is not printed, and with one missing the text stops there."""
    out, at, values = "", 0, iter(args)

    def column() -> int:
        return len(out[out.rfind("\n") + 1:].expandtabs(8)) + 1

    try:
        while at < len(template):
            ch = template[at]
            if ch == "\\":
                ch, at = _unescaped(template, at)
                out += ch
                continue
            if ch != "%":
                out += ch
                at += 1
                continue
            if template[at + 1:at + 2] == "%":
                out += "%"
                at += 2
                continue
            blank = re.match(r"%(\d+)([wt])", template[at:])
            if blank:
                n = int(blank[1])
                out += " " * (n if blank[2] == "w" else max(0, n - column()))
                at += blank.end()
                continue
            found = _SPEC.match(template, at)
            if found is None:
                return out, True
            left, zero, width, decpl, kind = found.groups()
            at = found.end()
            left = bool(left)
            if width == "*":
                size = int(next(values).value)
                left, size = size < 0, abs(size)     # a - before the * is lost
            else:
                size = int(width) if width else 0
            places = int(next(values).value) if decpl == "*" else (
                int(decpl) if decpl else None)
            radix = 10
            if kind == "r":
                base = template[at:at + 1].lower()
                if base == "*":
                    radix, at = int(next(values).value), at + 1
                elif base.isalnum():
                    radix, at = int(base, 36), at + 1
            value = next(values)
            if kind in "wt" and value.type != CHAR:
                n = int(value.value)
                out += " " * (n if kind == "w" else max(0, n - column()))
                continue
            if value.type == CHAR:
                text = value.value if places is None else value.value[:abs(places)]
            else:
                text = _number(value, kind, places, size or None, radix)
            out += text.ljust(size) if left else text.rjust(size, "0" if zero else " ")
    except StopIteration:
        return out, False
    return out, True


def plain(o: Op) -> str:
    """print's own format, and the one a value is shown in."""
    if o.type == CHAR:
        return o.value
    if o.type == BOOL:
        return "YES" if o.value else "NO"
    if o.type in (REAL, DOUBLE):
        return _number(o, "g", None, None, 10)
    return str(int(o.value))


# -------------------------------------------------------------- the header

_STANDARD_TEXT = ("title", "pixfile")


class Header:
    """An image's header as IMIO gives it to a task: values by IRAF's types, a keyword
    in any case, and a card that is set again goes to the end, as IRAF puts it."""

    def __init__(self, header, name: str):
        self.header, self.name = header, name
        self.changes: list[str] = []

    def text(self, key: str) -> str | None:
        """imgstr."""
        from ..tasks.imutil import image_parameter

        return image_parameter(self.header, self.name, key)

    def get(self, key: str) -> Op | None:
        """imgftype and the imget's; None without the keyword."""
        text = self.text(key)
        if text is None:
            return None
        field = key.lower().removeprefix("i_")
        if field.startswith("naxis") or field == "pixtype":
            return scalar(INT, int(text))
        if field in _STANDARD_TEXT:
            return Op(CHAR, text)
        if field in ("minpixval", "maxpixval"):
            return scalar(DOUBLE, 0.0)
        value = self.header[key.upper()]
        if isinstance(value, str):
            return Op(CHAR, value.rstrip())
        if isinstance(value, (bool, np.bool_)):
            return scalar(INT, int(value))
        if text.isdigit() and int(text) <= 2147483647:
            return scalar(INT, int(text))
        number = iraffmt.ctod(text)
        return Op(CHAR, "") if number is None else scalar(DOUBLE, number)

    def keyword(self, key: str) -> Op | None:
        """asthedit's: a string that is all a number is the number."""
        o = self.get(key)
        return typed(o.value) if o is not None and o.type == CHAR else o

    def _forget(self, key: str) -> None:
        key = key.upper()[:8].strip()
        if key in self.header:
            del self.header[key]

    def put(self, key: str, o: Op, task: str) -> None:
        """imdelf and the imadd's."""
        from ..tasks.imutil import _put

        old = self.text(key)
        field = key.lower().removeprefix("i_")
        if field == "title":
            key = "OBJECT"
        elif key == field and field.startswith("naxis") or field in ("pixtype", "pixfile"):
            advice.fail(f"{key} says what the image is, not what it is of, and cannot be set",
                        "imcopy a section, or chpixtype's place, imcopy --pixtype")
        text, kind = _card_text(o)
        name = key.upper()[:8].strip()
        if not re.fullmatch(r"[A-Z0-9_-]+", name):
            advice.fail(f"'{key}' cannot be the name of a FITS keyword",
                        "letters, digits, - and _, eight at most")
        if field == "title":
            _put(self.header, name, text, kind=kind)
        else:
            self._forget(name)
            _put(self.header, name, text, kind=kind)
        self.changes.append(f"{task}: {name} = {text}" + (
            ", added" if old is None else f", was {old}"))

    def delete(self, key: str, task: str) -> None:
        old = self.text(key)
        if old is None or key.upper()[:8].strip() not in self.header:
            return
        self._forget(key)
        self.changes.append(f"{task}: deleted {key.upper()} (was {old})")


def _card_text(o: Op) -> tuple[str, str]:
    """impstr's text for a value: seven figures of a real, a double's as many as fit."""
    if o.type == CHAR:
        return o.value.rstrip()[:68], "str"
    if o.type == BOOL:
        return "T" if o.value else "F", "bool"
    if o.type in (INT, SHORT, LONG):
        return str(int(o.value)), "int"
    value = float(o.value)
    if o.type == REAL:
        return iraffmt.printf(value, "g", iraffmt.NDIGITS_RP), "real"
    for places in range(iraffmt.NDIGITS_DP - 1, iraffmt.NDIGITS_RP - 1, -1):
        text = iraffmt.printf(value, "g", places, double=True)
        if len(text) < 20:
            break
    return text, "real"


def typed(text: str) -> Op:
    """A word as lexnum takes it: a number when all of it is one, or else a string."""
    kind, nchars = evexpr.lexnum(text)
    if kind == evexpr.NON or not nchars or nchars != len(text):
        return Op(CHAR, text)
    if kind == evexpr.REAL:
        if text == "INDEF":
            return scalar(DOUBLE, evvexpr.INDEFD)
        return scalar(DOUBLE, iraffmt.ctod(text))
    # ctoi reads decimal digits, and stops at what is not one: 0x1f is 0, 7b is 7.
    found = re.match(r"\s*[-+]?\d+", text)
    value = int(found[0]) if found else 0
    return scalar(INT, value if abs(value) <= 2147483647 else INDEFI)


def words(line: str) -> list[str]:
    """gargwrd over a line: words, or strings between quotes."""
    out, at = [], 0
    while True:
        while at < len(line) and line[at] in " \t\n":
            at += 1
        if at >= len(line):
            return out
        delim = line[at] if line[at] in "'\"" else ""
        at += len(delim)
        word = ""
        while at < len(line):
            ch = line[at]
            if (ch == delim) if delim else (ch in " \t\n"):
                break
            if ch == "\\":
                if delim and line[at + 1:at + 2] == delim:
                    ch, at = delim, at + 2
                else:
                    ch, at = _unescaped(line, at)
                word += ch
                continue
            word += ch
            at += 1
        at += len(delim)
        out.append(word)


# --------------------------------------------------------------- the calculator

class TaskError(RuntimeError):
    """What the commands stop the task with: IRAF's reason, or error()'s."""


def _numbers(args: list[Op]) -> list[float]:
    """ast_func's operands as doubles; a string that is no number is 0."""
    out = []
    for o in args:
        if o.type == CHAR:
            value = iraffmt.ctod(o.value)
            out.append(0.0 if value is None else value)
        else:
            out.append(float(o.value))
    return out


_ARGS = {"sexstr": -1, "epoch": -1, "julday": -1, "mst": -2, "precess": 4, "ra_precess": 4,
         "dec_precess": 4, "airmass": 4, "eairmass": 5, "obsdb": 2, "arcsep": 4,
         "if": 1, "format": -1, "print": 0, "printf": -1, "error": 1, "clget": 1, "clput": 2,
         "scan": -1, "fscan": 0, "imget": 1, "imput": 2, "imdel": 1}
SIDEREAL = 1.00273790935


class Calculator:
    """astcalc's or asthedit's state: the variables, the image, the table, and where
    what is printed goes. `clget` answers for a parameter by its name, None if none."""

    def __init__(self, task: str, say: Callable[[str], None],
                 clget: Callable[[str], object] | None = None):
        self.task, self.say = task, say
        self.symbols: dict[str, Op] = {}
        self.image: Header | None = None
        self.table: list[str] | None = None
        self.row = 0
        self.given: dict[str, object] = {}
        self.parameter = clget or (lambda name: None)
        self.eval = True
        self.warnings: list = []

    # ------------------------------------------------------------- variables

    def store(self, name: str, o: Op) -> None:
        if o.type == CHAR:
            self.symbols[name] = Op(CHAR, o.value[:SZ_LINE])
        elif o.type in (REAL, DOUBLE):
            self.symbols[name] = scalar(DOUBLE, float(o.value))
        else:
            self.symbols[name] = scalar(INT, int(o.value))

    def variable(self, name: str) -> Op:
        found = self.symbols.get(name)
        if found is None:
            raise ExprError(f"variable `{name}' not found")
        return found

    def operand(self, name: str) -> Op:
        """ac_getop, and ah_getop: a header keyword unless it begins with $."""
        if self.task == "astcalc" or name.startswith("$"):
            return self.variable(name)
        found = self.image.keyword(name) if self.image is not None else None
        if found is None:
            raise ExprError(f"image keyword `{name}' not found")
        return found

    def value(self, text: str) -> Op:
        return evvexpr.Expression(text).evaluate(self.operand, ufcn=self.call)

    # ------------------------------------------------------------- functions

    def call(self, name: str, args: list[Op]) -> Op:
        """ast_func and ast_iofunc."""
        wanted = _ARGS.get(name)
        if wanted is None:
            raise ExprError(f"unknown function `{name}' called")
        if wanted > 0 and len(args) != wanted:
            raise ExprError(f"function `{name}' requires {wanted} arguments")
        if wanted < 0 and len(args) < -wanted:
            raise ExprError(f"function `{name}' requires at least {-wanted} arguments")
        return getattr(self, "_" + name)(args)

    def _when(self, args: list[Op], more: int) -> float:
        """The epoch of a date and time; the time given wins over the date's own."""
        from .rvcorrect import dtm_decode

        date = dtm_decode(args[0].value) if args[0].type == CHAR else None
        if date is None:
            raise ExprError("unrecognized date format")
        year, month, day, hours = date
        if len(args) > more:
            hours = _numbers(args)[1]
        return asttools.date_to_epoch(year, month, day, hours or 0.0)

    def _sexstr(self, args):
        x = _numbers(args)
        places = max(0, int(math.floor(x[1] + 0.5))) if len(x) > 1 else 0
        return Op(CHAR, iraffmt.dtoc(x[0] + float(np.float32(1e-7)), places, "h"))

    def _epoch(self, args):
        return scalar(DOUBLE, self._when(args, 1))

    def _julday(self, args):
        return scalar(DOUBLE, asttools.julday(self._when(args, 1)))

    def _mst(self, args):
        jd = asttools.julday(self._when(args, 2))
        return Op(CHAR, iraffmt.dtoc(asttools.mst(jd, -_numbers(args)[-1]), 2, "h"))

    def _precess(self, args):
        ra, dec, y1, y2 = _numbers(args)
        ra, dec = asttools.precess(ra, dec, y1, y2)
        return Op(CHAR, formatted("%11.2h %11.1h %7g",
                                  [scalar(DOUBLE, v) for v in (ra, dec, y2)])[0])

    def _ra_precess(self, args):
        return Op(CHAR, iraffmt.dtoc(asttools.precess(*_numbers(args))[0], 2, "h"))

    def _dec_precess(self, args):
        return Op(CHAR, iraffmt.dtoc(asttools.precess(*_numbers(args))[1], 2, "h"))

    def _airmass(self, args):
        ra, dec, st, latitude = _numbers(args)
        return scalar(DOUBLE, asttools.airmassx(st - ra, dec, latitude))

    def _eairmass(self, args):
        ra, dec, st, exptime, latitude = _numbers(args)
        half = exptime / 3600.0 * SIDEREAL / 2.0
        total = asttools.airmassx(st - ra, dec, latitude)
        st += half
        total += 4 * asttools.airmassx(st - ra, dec, latitude)
        st += half
        total += asttools.airmassx(st - ra, dec, latitude)
        return scalar(DOUBLE, total / 6.0)

    def _obsdb(self, args):
        from . import observatory

        site, name = (o.value if o.type == CHAR else plain(o) for o in args)
        card = observatory.entry(site)
        if card is None:
            raise ExprError(f"observatory `{site}' not found: `harwood observatory list` "
                            "shows them")
        if name not in card:
            raise ExprError(f"OBSGSTR: Observatory parameter not found ({name})")
        return Op(CHAR, card[name])

    def _arcsep(self, args):
        return scalar(DOUBLE, asttools.arcsep(*_numbers(args)))

    def _if(self, args):
        o = args[0]
        return scalar(BOOL, o.value[:1] in ("y", "Y") if o.type == CHAR else o.value != 0)

    def _format(self, args):
        if args[0].type != CHAR:
            raise ExprError("invalid print format")
        return Op(CHAR, self._printed(args))

    def _printed(self, args) -> str:
        text, enough = formatted(args[0].value, args[1:])
        if not enough:
            self.warnings.append(advice.warn(
                f"'{args[0].value}' has more formats than there are values for",
                "the text stops at the first without one; %% prints a %"))
        return text

    def _print(self, args):
        self.say(" ".join(plain(o) for o in args) + "\n")
        return scalar(INT, 0)

    def _printf(self, args):
        if args[0].type != CHAR:
            raise ExprError("invalid print format")
        self.say(self._printed(args))
        return scalar(INT, 0)

    def _error(self, args):
        if args[0].type != CHAR:
            raise ExprError("error function requires string argument")
        raise TaskError(args[0].value)

    def _clget(self, args):
        name = self._name(args[0])
        value = self.given.get(name)
        if value is None:
            value = self.parameter(name)
        if value is None:
            raise ExprError(f"parameter `{name}' not found: "
                            f"give it with --define {name}=value")
        if isinstance(value, bool):
            value = "yes" if value else "no"
        return typed(str(value))

    def _clput(self, args):
        name = args[0].value if args[0].type == CHAR else plain(args[0])
        self.given[name] = plain(args[1])
        return Op(CHAR, f"clput: {name} = {plain(args[1])}")

    def _assign(self, names: list[Op], found: list[str]) -> Op:
        n = 0
        for o, word in zip(names, found, strict=False):
            if o.type != CHAR:
                raise ExprError("the names of the variables go between quotes: "
                                'fscan ("name", "ra")')
            self.symbols[o.value] = typed(word)
            n += 1
        return scalar(INT, n)

    def _scan(self, args):
        if args[0].type != CHAR:
            raise ExprError("scan function requires string argument")
        return self._assign(args[1:], words(args[0].value))

    def _fscan(self, args):
        if self.table is None:
            raise ExprError("no text file for fscan")
        if self.row >= len(self.table):
            raise ExprError("end of text file in fscan")
        self.row += 1
        return self._assign(args, words(self.table[self.row - 1]))

    def _header(self, name: str) -> Header:
        if self.image is None:
            raise ExprError(f"no image for {name}")
        return self.image

    @staticmethod
    def _name(o: Op) -> str:
        if o.type != CHAR:
            raise ExprError('the name of a keyword goes between quotes: imget ("ra")')
        return o.value

    def _imget(self, args):
        return self._header("imget").get(self._name(args[0])) or Op(CHAR, "")

    def _imput(self, args):
        im, key = self._header("imput"), self._name(args[0])
        old = im.text(key)
        im.put(key, args[1], self.task)
        was = "" if old is None else f"{old} -> "
        return Op(CHAR, f"imput: {key} = {was}{im.text(key)}")

    def _imdel(self, args):
        im, key = self._header("imdelete"), self._name(args[0])
        old = im.text(key)
        if old is None:
            return Op(CHAR, f"imdel: {key} not found")
        im.delete(key, self.task)
        return Op(CHAR, f"imdel: {key} = {old} (DELETED)")


# ------------------------------------------------------------------ commands

def statements(lines: Iterable[str]) -> Iterable[str]:
    """The commands: lines that end in a backslash joined, comments and blanks gone. A #
    between quotes stays (IRAF cuts there, and then finds the quote open)."""
    pending = ""
    for line in lines:
        line = line.rstrip("\n").rstrip("\r")
        pending += line
        if pending.endswith("\\"):
            pending = pending[:-1]
            continue
        text, pending = _uncommented(pending).strip(" \t"), ""
        if text:
            yield text
    text = _uncommented(pending).strip(" \t")
    if text:
        yield text


def divided(text: str) -> list[str]:
    """Statements on one line, separated by ; outside quotes."""
    out, quote = [""], ""
    for ch in text:
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch in ";\n":
            out.append("")
            continue
        out[-1] += ch
    return out


def _uncommented(text: str) -> str:
    quote = ""
    for at, ch in enumerate(text):
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "'\"" and ch in text[at + 1:]:
            quote = ch
        elif ch == "#":
            return text[:at]
    return text


_NAME = re.compile(r"\$?[A-Za-z][A-Za-z0-9_.$]*")
_SPECIAL = {"if", "else", "endif", "print", "printf", "quit"}


def split(text: str, task: str, oldstyle: bool = False) -> tuple[str, str]:
    """A command as the name it sets and the expression; no name for what is only
    evaluated. In asthedit a name alone is a keyword to delete."""
    if text.startswith("@"):
        end = text.find(text[1:2], 2) if len(text) > 1 else -1
        if end < 0:
            raise ExprError(f"Syntax error `{text}'")
        name, at = text[2:end], end + 1
    else:
        found = _NAME.match(text)
        if found is None:
            return "", text.lstrip(" \t=")
        name, at = found[0], found.end()
    rest = text[at:].lstrip(" \t")
    if rest.startswith("=") or (task == "asthedit" and not rest):
        return name, rest.lstrip(" \t=")
    if task == "asthedit" and oldstyle and name not in _SPECIAL:
        return name, rest.lstrip(" \t=")
    return "", text.lstrip(" \t=")


def _is_if(text: str) -> bool:
    return text.startswith(("if ", "if("))


def evaluate(calc: Calculator, name: str, text: str, verbose: bool) -> None:
    """ac_evaluate and ah_evaluate: one command."""
    header = calc.task == "asthedit"
    word = name if header else text
    if word == "endif":
        calc.eval = True
        return
    if word == "else":
        calc.eval = not calc.eval
        return
    if not calc.eval:
        return
    o = calc.value(text) if text else None
    if not name:
        if o is not None and _is_if(text):
            calc.eval = bool(o.value)
        return
    if not header or name.startswith("$"):
        if o is None:
            return
        if verbose:
            calc.say(f"  {name} = {plain(o)}\n")
        calc.store(name, o)
        return
    im = calc.image
    old = im.text(name)
    if o is None:
        if verbose and old is not None:
            calc.say(f"  {name} = {old} -> DELETED\n")
        im.delete(name, calc.task)
        return
    if verbose:
        was = "" if old is None else f"{old} -> "
        calc.say(f"  {name} = {was}{plain(o)}\n")
    im.put(name, o, calc.task)


def clock(calc: Calculator, verbose: bool, now: float | None = None) -> None:
    """$D $T $GMD $GMT $GMDT: when the task began, here and at Greenwich."""
    here, there = time.localtime(now), time.gmtime(now)
    day = "%d/%m/%y" if calc.task == "asthedit" else "%Y-%m-%d"
    for name, text in (("$D", time.strftime(day, here)),
                       ("$T", time.strftime("%H:%M:%S", here)),
                       ("$GMD", time.strftime("%Y-%m-%d", there)),
                       ("$GMT", time.strftime("%H:%M:%S", there)),
                       ("$GMDT", time.strftime("%Y-%m-%dT%H:%M:%S", there))):
        if verbose:
            calc.say(f"  {name} = {text}\n")
        calc.store(name, Op(CHAR, text))
