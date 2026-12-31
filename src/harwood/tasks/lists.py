"""IRAF's lists package: average, raverage, columns, lintran, table, tokens, unique, words and
rgcursor. rimcursor is in utilities.

From iraf-community 2.18: pkg/lists. See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult
from .protools import _text

_POSITIONAL = {"positional": True}

WHY = {
    "average": "The sigma is the scatter of the numbers, not the error of their mean: that "
               "is smaller by the square root of how many there are.",
    "sample": "The sums of the last sample were kept, so numbers can go in or come out "
              "without the others being read again.",
    "running": "Each line is the mean of as many points as the window has, and the next one "
               "drops the oldest and takes one more: what is slow stays and the noise goes "
               "down.",
    "sort": "Points that are near in x have to be near in the list, for the window goes by "
            "their order.",
    "columns": "Each column is a file, line for line, for a task that takes one list for each "
               "thing.",
    "linear": "From the old origin, scaled, turned from x towards y, and then put at the new "
              "origin. Everything else on the line stays.",
    "table": "The texts go down each column and then to the next, as many columns as fit.",
    "tokens": "A name, a number, an operator, a text in quotes: one a line, for a program or "
              "a count to go through.",
    "unique": "Only a line equal to the one before it is dropped, so a list has to be sorted "
              "first for all the repeated ones to go.",
    "words": "Blanks separate words, and quotes keep some together.",
    "cursor": "A list made by pointing, for any task that takes the cursor from a file.",
}


def _names(files: list[str]) -> list[str]:
    from ..core import images

    return [name for item in files for name in images.split_list(item)]


def _files(what: str = "Text files, or STDIN.") -> list[str]:
    return Field(["STDIN"], description=what, json_schema_extra=_POSITIONAL)


# ------------------------------------------------------------- average

class AverageParams(TaskParams):
    option: Literal["new_sample", "add", "sub", "subtract"] = Field(
        "new_sample", description="Begin a sample, or add numbers to the last one, or take "
                                  "them out of it.", json_schema_extra=_POSITIONAL)
    input: list[str] = Field(["STDIN"], description="Text files with a number at the "
                                                    "beginning of each line, or STDIN.")


def _sample_file() -> Path:
    from ..core import graph

    return graph._last_path().with_name("average.json")


def _load_sample():
    import json

    from ..core import lists

    try:
        kept = json.loads(_sample_file().read_text(encoding="utf-8"))
        return lists.Sample(kept["n"], kept["sums"], kept["exact"])
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
        return None


def _keep_sample(sample) -> str | None:
    import json

    try:
        file = _sample_file()
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps({"n": sample.n, "sums": sample.sums,
                                    "exact": [str(v) for v in sample.exact]}),
                        encoding="utf-8")
    except OSError:
        return advice.warn(f"the sample could not be kept in {_sample_file()}",
                           "average add and average sub will not find it: give all the files "
                           "at once in --input")
    return None


@register
class Average(Task[AverageParams]):
    """IRAF's average, from pkg/lists/average.cl."""

    name = "average"
    package = "lists"
    description = "The mean and the scatter of a list of numbers."
    Params = AverageParams

    def plan(self, params: AverageParams) -> list[Step]:
        steps = [Step("average", ", ".join(params.input), why=WHY["average"])]
        if params.option != "new_sample":
            steps.insert(0, Step("sample", params.option, why=WHY["sample"]))
        return steps

    def execute(self, params: AverageParams) -> TaskResult:
        from ..core import lists

        sample, sign = lists.Sample(), 1
        if params.option != "new_sample":
            sign = 1 if params.option == "add" else -1
            sample = _load_sample()
            if sample is None:
                advice.fail("there is no sample to change",
                            "run average on a list first, and then add to it or take from it")
        skipped = 0
        for name in _names(params.input):
            for line in _text(name).splitlines():
                values = lists.leading(line, 1)
                if values and values[0] != lists.INDEF:
                    sample.add(values[0], sign)
                elif not values and line.strip() and not line.lstrip().startswith("#"):
                    skipped += 1
        warnings = [_not_numbers(skipped)] if skipped else []
        if sample.n < 0:
            warnings.append(advice.warn("more numbers were taken out than there were",
                                        "begin again with average new_sample"))
        kept = _keep_sample(sample)
        if kept:
            warnings.append(kept)
        mean, sigma = sample.result()
        line = f"{lists.cl_real(mean)} {lists.cl_real(sigma)} {sample.n}"
        return TaskResult(data={"mean": mean, "sigma": sigma, "n": sample.n}, stdout=[line],
                          warnings=warnings, steps=self.plan(params))


def _not_numbers(count: int) -> str:
    return advice.warn(f"{count} lines do not begin with a number, and were left out",
                       "take the column that has the numbers with fields")


# ------------------------------------------------------------ raverage

class RaverageParams(TaskParams):
    input: str = Field(..., description="A list of y, or of x and y; or STDIN.",
                       json_schema_extra=_POSITIONAL)
    nwin: int = Field(..., ge=1, description="How many points in the window.",
                      json_schema_extra=_POSITIONAL)
    sort: bool = Field(False, description="Put the list in order of its first column before.")
    nsig: float = Field(0.0, ge=0, description="Write too the mean less and plus this many "
                                               "sigma.")


@register
class Raverage(Task[RaverageParams]):
    """IRAF's raverage, from pkg/lists/raverage.cl."""

    name = "raverage"
    package = "lists"
    description = "The running mean and scatter of a list."
    Params = RaverageParams

    def plan(self, params: RaverageParams) -> list[Step]:
        steps = [Step("average", f"{params.input}, {params.nwin} points at a time",
                      why=WHY["running"])]
        if params.sort:
            steps.insert(0, Step("sort", params.input, why=WHY["sort"]))
        return steps

    def execute(self, params: RaverageParams) -> TaskResult:
        from ..core import lists

        lines = _text(params.input).splitlines()
        if params.sort:
            lines = lists.by_first(lines)
        xs, ys, skipped, unknown = [], [], 0, 0
        for line in lines:
            values = lists.leading(line, 2)
            if not values:
                skipped += bool(line.strip()) and not line.lstrip().startswith("#")
            elif lists.INDEF in values:
                unknown += 1
            else:
                xs.append(values[0] if len(values) == 2 else float(len(xs) + 1))
                ys.append(values[-1])
        warnings = [_not_numbers(skipped)] if skipped else []
        if unknown:
            warnings.append(advice.warn(f"{unknown} lines with INDEF were left out",
                                        "windows about them take points from further away"))
        if xs and len(xs) < params.nwin:
            warnings.append(advice.warn(
                f"the list has {len(xs)} points, fewer than the window",
                "give a smaller window: this is the mean of the whole list"))
        rows = lists.running(xs, ys, params.nwin, params.nsig)
        out = lists.running_lines(rows)
        if not rows:
            out = ["INDEF INDEF INDEF 0" + (" INDEF INDEF" if params.nsig > 0 else "")]
        names = ("x", "y", "sigma", "n", "lower", "upper")
        means = [dict(zip(names, row, strict=False)) for row in rows]
        return TaskResult(data={"means": means}, stdout=out, warnings=warnings,
                          steps=self.plan(params))


# ------------------------------------------------------------- columns

class ColumnsParams(TaskParams):
    filename: str = Field(..., description="A text file with columns, or STDIN.",
                          json_schema_extra=_POSITIONAL)
    numcols: int | None = Field(None, ge=1, description="How many columns; empty is as many "
                                                        "as the first line has.",
                                json_schema_extra=_POSITIONAL)
    outroot: str = Field("col.", description="What the files' names begin with; the number of "
                                             "the column comes after.")


@register
class Columns(Task[ColumnsParams]):
    """IRAF's columns, from pkg/lists/columns.x."""

    name = "columns"
    package = "lists"
    description = "Each column of a text file in a file of its own."
    Params = ColumnsParams

    def plan(self, params: ColumnsParams) -> list[Step]:
        return [Step("split", f"{params.filename} -> {params.outroot}1, {params.outroot}2...",
                     why=WHY["columns"])]

    def execute(self, params: ColumnsParams) -> TaskResult:
        from ..core import lists

        rows = [lists.words(line) for line in _text(params.filename).splitlines()
                if line.strip() and not line.lstrip().startswith("#")]
        if not rows:
            advice.fail(f"{params.filename} has no lines with data", "check the file: "
                        "comments and blank lines do not count")
        count = params.numcols or len(rows[0])
        files = [Path(f"{params.outroot}{k}") for k in range(1, count + 1)]
        there = [str(f) for f in files if f.exists()]
        if there:
            advice.fail(f"{there[0]} already exists", "give another --outroot, or delete it",
                        FileExistsError)
        for k, file in enumerate(files):
            file.parent.mkdir(parents=True, exist_ok=True)
            with open(file, "w", encoding="utf-8", newline="\n") as out:
                out.writelines(f"{row[k] if k < len(row) else ''}\n" for row in rows)
        warnings = []
        short, long = sum(len(r) < count for r in rows), sum(len(r) > count for r in rows)
        if short:
            warnings.append(advice.warn(f"{short} lines have fewer than {count} columns",
                                        "the files have a blank line there, and so go on "
                                        "being in step"))
        if long and params.numcols is None:
            warnings.append(advice.warn(f"{long} lines have more than {count} columns",
                                        "the first line has that many: say how many to take "
                                        "after the file's name"))
        return TaskResult(outputs=files, data={"lines": len(rows), "columns": count},
                          warnings=warnings, steps=self.plan(params))


# ------------------------------------------------------------- lintran

class LintranParams(TaskParams):
    files: list[str] = _files("Text files with x and y in two of their columns, or STDIN.")
    xfield: int = Field(1, ge=1, le=100, description="The column that has x.")
    yfield: int = Field(2, ge=1, le=100, description="The column that has y.")
    min_sigdigits: int = Field(3, ge=1, description="Write at least this many digits; more if "
                                                    "the number read has them.")
    x1: float = Field(0.0, description="x of the origin in the list.")
    y1: float = Field(0.0, description="y of the origin in the list.")
    xscale: float = Field(1.0, description="Multiply by this in x, from the origin.")
    yscale: float = Field(1.0, description="Multiply by this in y.")
    angle: float = Field(0.0, description="Turn by this about the origin, in degrees from x "
                                          "towards y.")
    x2: float = Field(0.0, description="x of the origin in the new list.")
    y2: float = Field(0.0, description="y of the origin in the new list.")
    radians: bool = Field(False, description="The angle is in radians.")


@register
class Lintran(Task[LintranParams]):
    """IRAF's lintran, from pkg/lists/lintran.x."""

    name = "lintran"
    package = "lists"
    description = "Shift, scale and turn the coordinates of a list."
    Params = LintranParams

    def plan(self, params: LintranParams) -> list[Step]:
        unit = "rad" if params.radians else "deg"
        return [Step("transform",
                     f"({params.x1:g}, {params.y1:g}) -> ({params.x2:g}, {params.y2:g}), "
                     f"x {params.xscale:g}, y {params.yscale:g}, {params.angle:g} {unit}",
                     why=WHY["linear"])]

    def execute(self, params: LintranParams) -> TaskResult:
        from ..core import lists

        move = lists.Linear(params.x1, params.y1, params.xscale, params.yscale, params.angle,
                            params.x2, params.y2, params.radians)
        out, warnings, done = [], [], 0
        for name in _names(params.files):
            left: dict[str, list[int]] = {"fields": [], "x": [], "y": []}
            for number, line in enumerate(_text(name).splitlines(), 1):
                if not line.strip() or line.lstrip().startswith("#"):
                    out.append(line)
                    continue
                text, why = lists.transformed(line, params.xfield, params.yfield,
                                              params.min_sigdigits, move)
                out.append(text)
                if why:
                    left[why].append(number)
                else:
                    done += 1
            if left["fields"]:
                warnings.append(advice.warn(
                    f"Not enough fields in file '{name}', line {_some(left['fields'])}",
                    "they are as they were: check --xfield and --yfield"))
            for axis in ("x", "y"):
                if left[axis]:
                    warnings.append(advice.warn(
                        f"Bad {axis} value in file '{name}' at line {_some(left[axis])}",
                        "they are as they were: check --xfield and --yfield"))
        return TaskResult(data={"transformed": done}, stdout=out, warnings=warnings,
                          steps=self.plan(params))


def _some(numbers: list[int]) -> str:
    text = ", ".join(map(str, numbers[:8]))
    return text + (", ..." if len(numbers) > 8 else "")


# --------------------------------------------------------------- table

class TableParams(TaskParams):
    input_files: list[str] = _files("Text files with a text on each line, or STDIN.")
    first_col: int = Field(7, ge=1, description="Where on the line the table begins.")
    last_col: int = Field(0, ge=0, description="Where it ends; 0 is the terminal's width, or "
                                               "80 when there is none.")
    ncols: int = Field(0, ge=0, description="How many columns at most; 0 is as many as fit.")
    maxstrlen: int = Field(0, ge=0, description="Cut the texts at this many characters; 0 is "
                                                "the width of the table.")


@register
class Table(Task[TableParams]):
    """IRAF's table, from pkg/lists/table.x and strtbl."""

    name = "table"
    package = "lists"
    description = "A list of names, in columns side by side."
    Params = TableParams

    def plan(self, params: TableParams) -> list[Step]:
        return [Step("format", ", ".join(params.input_files), why=WHY["table"])]

    def execute(self, params: TableParams) -> TaskResult:
        import shutil
        import sys

        from ..core import lists

        last = params.last_col
        if not last:
            last = shutil.get_terminal_size((80, 24)).columns if sys.stdout.isatty() else 80
        across = last - params.first_col + 1
        if across < 1:
            advice.fail(f"the table would end at column {last}, before it begins",
                        "give a --last_col greater than --first_col")
        longest = min(params.maxstrlen or across, across)
        names = _names(params.input_files)
        out, count, cut = [], 0, 0
        for name in names:
            texts = [line for line in _text(name).splitlines() if line.strip()]
            if len(names) > 1:
                out += ["", f"==> {name} <=="]
            if not params.maxstrlen:
                cut += sum(len(t) > longest for t in texts)
            count += len(texts)
            texts = [t for t in (t[:longest] for t in texts) if t.strip()]
            out += lists.table(texts, params.first_col, last, longest, params.ncols)
        warnings = [advice.warn(f"{cut} texts are longer than the table, and were cut",
                                "give a greater --last_col")] if cut else []
        return TaskResult(data={"texts": count}, stdout=out, warnings=warnings,
                          steps=self.plan(params))


# -------------------------------------------------------------- tokens

class TokensParams(TaskParams):
    files: list[str] = _files()
    ignore_comments: bool = Field(True, description="Leave the comments out.")
    begin_comment: str = Field("#", description="What begins a comment.")
    end_comment: str = Field("eol", min_length=1,
                             description="What ends it; eol is the end of the line.")
    newlines: bool = Field(True, description="Write a blank line where a line ended.")


@register
class Tokens(Task[TokensParams]):
    """IRAF's tokens, from pkg/lists/tokens.x and ctotok."""

    name = "tokens"
    package = "lists"
    description = "Break a program or a text into its tokens, one a line."
    Params = TokensParams

    def plan(self, params: TokensParams) -> list[Step]:
        return [Step("tokens", ", ".join(params.files), why=WHY["tokens"])]

    def execute(self, params: TokensParams) -> TaskResult:
        from ..core import lists

        begin = params.begin_comment if params.ignore_comments else ""
        out, warnings = [], []
        for name in _names(params.files):
            found, still = lists.tokens(_text(name).splitlines(), begin, params.end_comment,
                                        params.newlines)
            out += found
            if still:
                warnings.append(advice.warn(
                    f"{name} ends inside a comment",
                    "what is after its beginning was left out: check --end_comment"))
        return TaskResult(data={"tokens": sum(bool(t) for t in out)}, stdout=out,
                          warnings=warnings, steps=self.plan(params))


# -------------------------------------------------------------- unique

class UniqueParams(TaskParams):
    files: list[str] = _files()


@register
class Unique(Task[UniqueParams]):
    """IRAF's unique, from pkg/lists/unique.x."""

    name = "unique"
    package = "lists"
    description = "Drop the lines equal to the one before."
    Params = UniqueParams

    def plan(self, params: UniqueParams) -> list[Step]:
        return [Step("compare", ", ".join(params.files), why=WHY["unique"])]

    def execute(self, params: UniqueParams) -> TaskResult:
        names = _names(params.files)
        out, dropped = [], 0
        for name in names:
            if len(names) > 1:
                out += ["", "", f"==> {name} <=="]
            before = None
            for line in _text(name).splitlines():
                if line == before:
                    dropped += 1
                    continue
                out.append(line)
                before = line
        return TaskResult(data={"dropped": dropped}, stdout=out, steps=self.plan(params))


# --------------------------------------------------------------- words

class WordsParams(TaskParams):
    files: list[str] = _files()


@register
class Words(Task[WordsParams]):
    """IRAF's words, from pkg/lists/words.x."""

    name = "words"
    package = "lists"
    description = "The words of a text, one a line."
    Params = WordsParams

    def plan(self, params: WordsParams) -> list[Step]:
        return [Step("words", ", ".join(params.files), why=WHY["words"])]

    def execute(self, params: WordsParams) -> TaskResult:
        from ..core import lists

        out = [word for name in _names(params.files) for line in _text(name).splitlines()
               for word in lists.words(line)]
        return TaskResult(data={"words": len(out)}, stdout=out, steps=self.plan(params))


# ------------------------------------------------------------ rgcursor

class RgcursorParams(TaskParams):
    cursor: str = Field("", description="A file of cursor reads instead of the window: x y "
                                        "wcs key. STDIN reads them from the terminal.")


@register
class Rgcursor(Task[RgcursorParams]):
    """IRAF's rgcursor, from pkg/lists/rgcursor.x: the reads as rcursor.x writes them."""

    name = "rgcursor"
    package = "lists"
    description = "Read the cursor on the last graph, and print the positions."
    Params = RgcursorParams

    def plan(self, params: RgcursorParams) -> list[Step]:
        return [Step("read", params.cursor or "the window", why=WHY["cursor"])]

    def execute(self, params: RgcursorParams) -> TaskResult:
        if params.cursor:
            lines = [line for line in _text(params.cursor).splitlines()
                     if line.strip() and not line.startswith("#")]
        else:
            lines = _pointed()
        return TaskResult(data={"reads": len(lines)}, stdout=lines, steps=self.plan(params))


def _pointed() -> list[str]:
    from ..core import display, graph

    last = graph.last()
    if last is None:
        advice.fail("there is no graph to point at", "draw one first, with contour, graph or "
                                                     "another task of plot")
    if display._autodetect() != "native":
        advice.fail("There is no window to read the cursor from",
                    "run it where there is a screen, or give the reads with --cursor.")
    from ..viewer.graph_panel import cursor

    return cursor(last)
