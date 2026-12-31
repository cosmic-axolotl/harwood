"""IRAF's utilities for text and numbers: bases, detab, entab, lcase, split, translit, ucase
and urand.

From iraf-community 2.18: pkg/utilities. See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult
from .lists import _POSITIONAL, _files, _names

WHY = {
    "bases": "A negative number is written as the computer keeps it, in two's complement: "
             "what is under unsigned is what those bits are without a sign.",
    "detab": "A tab goes to the next stop, wherever that is, so columns that are straight in "
             "one program are not in another. Blanks are the same everywhere.",
    "entab": "Blanks that go up to a stop are one tab, and the text looks the same where the "
             "stops are the same.",
    "case": "Letter by letter, with nothing else changed.",
    "translit": "Each character of the first set becomes the one in its place in the second, "
                "and the last of these serves for all that are left.",
    "delete": "The characters of the set go, and the others close up.",
    "split": "The pieces put together again, in the order of their numbers, are the file.",
    "urand": "The same seed gives the same numbers, here and in IRAF, so a test made with "
             "them can be made again.",
}


def _read(name: str) -> str:
    """The text, in Latin-1 if it is not UTF-8, with every character kept."""
    if name == "STDIN":
        return sys.stdin.read()
    if not Path(name).is_file():
        advice.fail(f"Cannot open file ({name})", "check the name, or give STDIN for a pipe",
                    FileNotFoundError)
    data = Path(name).read_bytes().replace(b"\r\n", b"\n")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _lines(text: str) -> list[str]:
    """What goes to the output: only a newline ends a line."""
    lines = text.split("\n")
    return lines[:-1] if lines[-1] == "" else lines


# ------------------------------------------------------------- bases

class BasesParams(TaskParams):
    i: str = Field(..., description="The integer: 256, or 256x in hexadecimal, or 256b in "
                                    "octal; 0x100, 0o400 and 0b1000 are taken too.",
                   json_schema_extra=_POSITIONAL)
    nbyte: Literal["0", "1", "2", "4"] = Field(
        "0", description="How many bytes to show; 0 is as many as the number needs.")
    verbose: bool = Field(True, description="Write the names of the columns.")


@register
class Bases(Task[BasesParams]):
    """IRAF's bases, from pkg/utilities/bases.cl."""

    name = "bases"
    package = "utilities"
    description = "An integer in decimal, hexadecimal, octal and binary."
    Params = BasesParams

    def plan(self, params: BasesParams) -> list[Step]:
        return [Step("bases", params.i, why=WHY["bases"])]

    def execute(self, params: BasesParams) -> TaskResult:
        from ..core import texttools

        value = texttools.integer(params.i)
        if value is None:
            advice.fail(f"{params.i} is not an integer", "write it as 256, or 100x in "
                        "hexadecimal, or 400b in octal")
        size = texttools.size_of(value)
        if not size:
            advice.fail(f"{params.i} is past 32 bits", "give a number from -2147483648 to "
                        "4294967295")
        nbyte = int(params.nbyte)
        warnings = []
        if nbyte and size > nbyte:
            warnings.append(advice.warn(f"{value} does not fit in {8 * nbyte} bits",
                                        "the bits are only the last ones: leave --nbyte out"))
        return TaskResult(data={"value": value, "bytes": nbyte or size}, warnings=warnings,
                          stdout=texttools.bases(value, nbyte, params.verbose),
                          steps=self.plan(params))


# ------------------------------------------------------------- detab, entab

class TabsParams(TaskParams):
    files: list[str] = _files()
    tablist: str = Field("9 +8", description="The columns with a stop, as '5 9 20', or the "
                                             "first and the step, as '9 +8'.")


class _Tabs(Task[TabsParams]):
    package = "utilities"
    Params = TabsParams

    def plan(self, params: TabsParams) -> list[Step]:
        return [Step(self.name, f"{', '.join(params.files)} (tablist: {params.tablist})",
                     why=WHY[self.name])]

    def execute(self, params: TabsParams) -> TaskResult:
        from ..core import texttools

        stop = texttools.tab_stops(params.tablist)
        if stop is None:
            advice.fail(f"'{params.tablist}' is not a list of tab stops",
                        "give the columns, as '5 9 20', or the first and the step, as '9 +8'")
        out = []
        for name in _names(params.files):
            out += [texttools.detab(line, stop) if self.name == "detab"
                    else texttools.entab(line, params.tablist) for line in _lines(_read(name))]
        return TaskResult(data={"lines": len(out)}, stdout=out, steps=self.plan(params))


@register
class Detab(_Tabs):
    """IRAF's detab, from pkg/utilities/t_detab.x."""

    name = "detab"
    description = "Turn the tabs of a text into blanks."


@register
class Entab(_Tabs):
    """IRAF's entab, from pkg/utilities/t_entab.x."""

    name = "entab"
    description = "Turn the blanks of a text into tabs where they fit."


# ------------------------------------------------------------- lcase, ucase

class CaseParams(TaskParams):
    files: list[str] = _files("Text files, or STDIN. With more than one, each goes to a file "
                              "of its own.")


class _Case(Task[CaseParams]):
    package = "utilities"
    Params = CaseParams
    upper = False
    suffix = ".lc"

    def plan(self, params: CaseParams) -> list[Step]:
        return [Step(self.name, ", ".join(params.files), why=WHY["case"])]

    def execute(self, params: CaseParams) -> TaskResult:
        from ..core import texttools

        names = _names(params.files)
        files = [Path(n + self.suffix) for n in names if len(names) > 1 and n != "STDIN"]
        for file in files:
            if file.exists():
                advice.fail(f"{file} already exists", "delete it, or give the files one at a "
                            "time with > and another name", FileExistsError)
        texts = [texttools.recase(_read(name), self.upper) for name in names]
        out = []
        for name, text in zip(names, texts, strict=True):
            if len(names) > 1 and name != "STDIN":
                Path(name + self.suffix).write_text(text, encoding="utf-8", newline="\n")
            else:
                out += _lines(text)
        return TaskResult(data={"files": len(names)}, outputs=files,
                          stdout=out if len(files) < len(names) else None,
                          steps=self.plan(params))


@register
class Lcase(_Case):
    """IRAF's lcase, from pkg/utilities/t_lcase.x."""

    name = "lcase"
    description = "A text in lower case."


@register
class Ucase(_Case):
    """IRAF's ucase, from pkg/utilities/t_ucase.x."""

    name = "ucase"
    description = "A text in upper case."
    upper = True
    suffix = ".uc"


# ------------------------------------------------------------- translit

class TranslitParams(TaskParams):
    infile: str = Field(..., description="Text files, or STDIN.",
                        json_schema_extra=_POSITIONAL)
    from_string: str = Field(..., description="The characters to change: abc, or a-z; ^a-z is "
                                              "all but those.",
                             json_schema_extra=_POSITIONAL)
    to_string: str | None = Field(None, description="What each becomes, in the same order; "
                                                    "the last one serves for the rest.",
                                  json_schema_extra=_POSITIONAL)
    delete: bool = Field(False, description="Take the characters out instead.")
    collapse: bool = Field(False, description="Write only one where the last character of "
                                              "to_string would come several times in a row.")


@register
class Translit(Task[TranslitParams]):
    """IRAF's translit, from pkg/utilities/t_translit.x."""

    name = "translit"
    package = "utilities"
    description = "Change some characters of a text into others, or take them out."
    Params = TranslitParams

    def plan(self, params: TranslitParams) -> list[Step]:
        if params.delete:
            return [Step("delete", params.from_string, why=WHY["delete"])]
        return [Step("translit", f"{params.from_string} -> {params.to_string}",
                     why=WHY["translit"])]

    def execute(self, params: TranslitParams) -> TaskResult:
        from ..core import texttools

        if not params.from_string.removeprefix("^"):
            advice.fail("no character to change", "give them in from_string, as a-z")
        if not params.delete and not params.to_string:
            advice.fail("there is nothing to change them into", "give to_string after "
                        "from_string, or --delete to take them out")
        out = "".join(texttools.translit(_read(name), params.from_string,
                                         params.to_string or "", params.delete,
                                         params.collapse)
                      for name in _names([params.infile]))
        return TaskResult(data={"characters": len(out)}, stdout=_lines(out),
                          steps=self.plan(params))


# ------------------------------------------------------------- split

class SplitParams(TaskParams):
    input: str = Field(..., description="The file to split.", json_schema_extra=_POSITIONAL)
    output: str = Field("seg", description="What the names of the pieces begin with; .001, "
                                           ".002 and so on come after.",
                        json_schema_extra=_POSITIONAL)
    nlines: int = Field(1000, ge=1, description="Lines in each piece of a text file.")
    nbytes: int = Field(16384, ge=1, description="Bytes in each piece of another file.")
    maxfiles: int = Field(999, ge=1, description="The most pieces to write; the number in "
                                                 "the names has as many digits.")
    verbose: bool = Field(True, description="Write the name and the size of each piece.")


@register
class Split(Task[SplitParams]):
    """IRAF's split, from pkg/utilities/t_split.x."""

    name = "split"
    package = "utilities"
    description = "Split a large file into smaller ones."
    Params = SplitParams

    def plan(self, params: SplitParams) -> list[Step]:
        return [Step("split", f"{params.input} -> {self._piece(params, 1)}, "
                              f"{self._piece(params, 2)}...", why=WHY["split"])]

    @staticmethod
    def _piece(params: SplitParams, k: int) -> str:
        return f"{params.output}.{k:0{len(str(params.maxfiles))}d}"

    def execute(self, params: SplitParams) -> TaskResult:
        from itertools import islice

        from ..core import texttools

        source = Path(params.input)
        if not source.is_file():
            advice.fail(f"Cannot open file ({params.input})", "check the name of the file",
                        FileNotFoundError)
        there = [name for k in range(1, params.maxfiles + 1)
                 if Path(name := self._piece(params, k)).exists()]
        if there:
            advice.fail(f"{there[0]} already exists", "give another name for the pieces, or "
                        "delete the old ones", FileExistsError)
        said, files, at, more = [], [], 1, False
        with open(source, "rb") as file:
            text = texttools.is_text(file.read(8192))
            file.seek(0)
            Path(self._piece(params, 1)).parent.mkdir(parents=True, exist_ok=True)
            for k in range(1, params.maxfiles + 1):
                if text:
                    lines = list(islice(file, params.nlines))
                    piece, size, unit = b"".join(lines), len(lines), "lines"
                else:
                    piece = file.read(params.nbytes)
                    size, unit = len(piece), "bytes"
                if not piece:
                    break
                files.append(Path(self._piece(params, k)))
                files[-1].write_bytes(piece)
                said.append(f"{files[-1]}: {size} {unit} @ {at}")
                at += size
            else:
                more = bool(file.read(1))
        warnings = []
        if more:
            warnings.append(advice.warn(f"{params.input} did not fit in {params.maxfiles} "
                                        "files",
                                        "the end of it is in none: delete the pieces and give "
                                        "more --maxfiles, or longer pieces"))
        return TaskResult(data={"pieces": len(files)}, outputs=files, warnings=warnings,
                          stdout=said if params.verbose else [], steps=self.plan(params))


# ------------------------------------------------------------- urand

class UrandParams(TaskParams):
    nlines: int = Field(10, ge=1, description="Lines.", json_schema_extra=_POSITIONAL)
    ncols: int = Field(1, ge=1, description="Numbers in each line.",
                       json_schema_extra=_POSITIONAL)
    ndigits: int = Field(4, ge=1, le=7, description="Digits of each number.")
    seed: int | None = Field(1, description="Where the sequence begins; INDEF takes it from "
                                            "the clock.")
    scale_factor: float = Field(1.0, description="What the numbers, from 0 to 1, are "
                                                 "multiplied by.")


@register
class Urand(Task[UrandParams]):
    """IRAF's urand, from pkg/utilities/t_urand.x and sys/osb/urand.x."""

    name = "urand"
    package = "utilities"
    description = "Random numbers, all values being as likely."
    Params = UrandParams

    def plan(self, params: UrandParams) -> list[Step]:
        return [Step("urand", f"{params.nlines} x {params.ncols}", why=WHY["urand"])]

    def execute(self, params: UrandParams) -> TaskResult:
        import time

        from ..core import texttools

        seed = params.seed
        if seed is None:
            seed = int(time.time()) - 315532800         # from 1980, as clktime
        if seed > 2147483647:
            advice.fail(f"the seed {seed} is past 32 bits", "give one up to 2147483647")
        return TaskResult(data={"seed": seed}, steps=self.plan(params),
                          stdout=texttools.uniform(params.nlines, params.ncols,
                                                   params.ndigits, seed, params.scale_factor))
