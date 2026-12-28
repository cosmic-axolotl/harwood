"""ptools -- work on photometry catalogues, IRAF's noao.digiphot.ptools.

Each job comes three times, as in IRAF: tx* on the text catalogues of phot, allstar and the
like, tb* on tables, and p* on either, a file at a time. pconvert makes a table of a text
catalogue and istable says which a file is.

IRAF's sort, renumber and calc write over their input. Here the new catalogue goes to this
run's directory; --output with the input's own name does as IRAF.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult

PACKAGE = "ptools"

WHY = {
    "dump": "The values are cut from the catalogue as they are written, not rounded again. "
            "An expression chooses the stars, on any field or parameter of the file.",
    "select": "A star is kept, whole, if the expression is true for it; the header is "
              "copied. A comparison with INDEF is worth thinking about: in a text catalogue "
              "INDEF is larger than any number, and in a table it is never selected.",
    "sort": "The stars change places and nothing in them changes. INDEF comes last, being "
            "the largest number, and descending is the same order turned round.",
    "renumber": "The numbers follow the order of the file. The new ones no longer match "
                "those of the catalogues this one came from.",
    "calc": "The field is written over in every star, in its own format: what the format "
            "does not show is lost. Only this field changes, so an error or a sky that "
            "depended on it is as it was.",
    "concat": "The catalogues are put one after the other, headers included, so they have "
              "to come from the same task. The numbers of the stars repeat: renumber "
              "afterwards.",
    "convert": "One column per field, and one per aperture for the arrays, MAG[1] and "
               "MAG[2]; the parameters become keywords. A table opens in astropy and "
               "TOPCAT, and takes new columns.",
    "write": "A new file, with the input left as it was.",
}

_FILES = "Catalogues: names, a,b,c, @list or patterns."
_OUTPUT = ("Where to write: a name for one catalogue, a,b,c or @list one for each, "
           "%old%new%, or a directory (ending in /). Left out, this run's own directory. "
           "IRAF writes over the input; name the input to do the same.")
_EXPR = "Which stars: an expression on fields and parameters, as in 'mag[1] < 18'; yes is all."


def _positional(description: str, **more):
    return Field(..., description=description, json_schema_extra={"positional": True}, **more)


# ------------------------------------------------------------------------ the files

def _files(names: list[str]) -> list[Path]:
    import glob

    from ..core import images

    out: list[Path] = []
    for item in names:
        for piece in images.split_list(str(item)):
            if piece.startswith("@"):
                if not Path(piece[1:]).is_file():
                    advice.fail(f"list file '{piece[1:]}' does not exist", "check its name",
                                FileNotFoundError)
                out += _files([line for line in Path(piece[1:]).read_text(
                    encoding="utf-8").split() if not line.startswith("#")])
            elif Path(piece).exists():
                out.append(Path(piece))
            else:
                found = sorted(glob.glob(piece)) if any(c in piece for c in "*?[") else []
                if not found:
                    advice.fail(f"catalogue '{piece}' does not exist", "check its name",
                                FileNotFoundError)
                out += [Path(f) for f in found]
    return out


def _what(path: Path) -> str:
    from ..core import ptables, ptools

    if ptools.is_text_catalogue(path):
        return "text"
    return "table" if ptables.is_table(path) else "other"


def _is_table(path: Path, kind: str) -> bool:
    """Which half of ptools reads a file, for a task that takes `kind` (tx, tb or p)."""
    what = _what(path)
    if what == "text" and kind != "tb":
        return False
    if what == "table" and kind != "tx":
        return True
    if what == "text":
        advice.fail(f"{path} is a text catalogue, and this task takes tables",
                    "the p task of the same name takes either, and pconvert makes a table")
    if what == "table":
        advice.fail(f"{path} is a table, and this task takes text catalogues",
                    "the p task of the same name takes either")
    if path.suffix == ".tab":
        advice.fail(f"{path} is a table in STSDAS' own format, which harwood does not read",
                    "in IRAF, tcopy file.tab file.fits makes it one that it does")
    advice.fail(f"{path} is neither an apphot or daophot catalogue nor a table",
                "the first line of a text one is #K IRAF; a table is FITS or ECSV")


def _named(where: str, files: list[Path], tables: list[bool]) -> list[Path]:
    """The name of each output; a table that is given no ending is FITS."""
    from ..core import images, output

    where = where.strip()
    if not where:
        folder = output.directory()
        names = [folder / f.name for f in files]
    elif where.endswith("/") or Path(where).is_dir():
        names = [Path(where) / f.name for f in files]
    elif "%" in where:
        names = [images.substitute(f, where) for f in files]
    else:
        if where.startswith("@"):
            if not Path(where[1:]).is_file():
                advice.fail(f"list file '{where[1:]}' does not exist", "check its name",
                            FileNotFoundError)
            names = [Path(n) for n in Path(where[1:]).read_text(encoding="utf-8").split()]
        else:
            names = [Path(n) for n in images.split_list(where)]
        if len(names) != len(files):
            advice.fail(f"{len(files)} catalogues and {len(names)} names to write",
                        "give one name for each, a directory ending in /, or %old%new%")
    out = []
    for name, source, table in zip(names, files, tables, strict=True):
        if table and name.suffix.lower() not in (".fits", ".fit", ".ecsv"):
            name = name.with_name(name.name + (
                ".ecsv" if source.suffix.lower() == ".ecsv" else ".fits"))
        out.append(name)
    if len({str(n) for n in out}) < len(out):
        advice.fail("two catalogues would be written with the same name",
                    "name each one with --output, or run them apart")
    for name in out:
        name.parent.mkdir(parents=True, exist_ok=True)
    return out


class _Catalogue(Task[TaskParams]):
    """What the three families share: a file at a time, through a text or a table job."""

    package = PACKAGE
    kind = "p"
    job = ""

    def _rewrite(self, params, files: list[Path], where: str, text, table,
                 measured) -> TaskResult:
        """Every file through text(lines) or table(table), each giving what to write and
        a row of numbers about it."""
        from ..core import ptables, ptools

        tables = [_is_table(f, self.kind) for f in files]
        made, rows = [], []
        for path, as_table in zip(files, tables, strict=True):
            if as_table:
                made.append(table(ptables.read(path)))
            else:
                made.append(text(ptools.read_lines(path)))
        names = _named(where, files, tables)
        for path, name, as_table, (what, row) in zip(files, names, tables, made, strict=True):
            if as_table:
                ptables.write(name, what)
            else:
                ptools.write_lines(name, what)
            rows.append({"file": str(path), "output": str(name), **row})
        steps = self.plan(params)
        steps[0].measured = measured(rows)
        return TaskResult(outputs=names, steps=steps, data={"rows": rows})


# ----------------------------------------------------------------------------- dump

class DumpParams(TaskParams):
    textfiles: list[str] = Field(..., description=_FILES)
    fields: str = _positional("Fields to print, in the order wanted: id,xcenter,mag[1]. A "
                              "short form (xc) or a pattern (*center) will do; * is all.")
    expr: str = Field("yes", description=_EXPR)
    headers: bool = Field(False, description="Print the names, units and formats too, so "
                                             "that the result is a catalogue again.")
    parameters: bool = Field(True, description="With headers, print the parameters as well.")


class TbdumpParams(TaskParams):
    tables: list[str] = Field(..., description=_FILES)
    columns: str = _positional("Columns to print, in the order wanted: id,mag[1]. Patterns "
                               "are allowed (m*); ~ in front asks for the others; '' is "
                               "all.")
    expr: str = Field("yes", description=_EXPR)
    datafile: str = Field("STDOUT", description="File for the rows; STDOUT prints them.")
    cdfile: str = Field("", description="File for the columns' names, types, formats and "
                                        "units; STDOUT prints them. Empty is none.")
    pfile: str = Field("", description="File for the parameters; STDOUT prints them. Empty "
                                       "is none.")
    rows: str = Field("-", description="Rows of the ones selected, as in 1-10,15; - is all.")
    pagwidth: int = Field(158, ge=1, le=1023, description="Width of the page: a longer row "
                                                          "goes on in another line.")


def _dump_table(path: Path, columns: str, expr: str, rows: str = "-",
                page: int = 1023) -> tuple[list[str], list[str], list[str]]:
    """The three files of tdump: columns, parameters and rows."""
    from ..core import ptables, ptools

    table = ptables.read(path)
    chosen = ptables.expand(table, columns)
    kept = ptables.select(table, expr)
    wanted = [kept[k - 1] for k in ptools.decode_ranges(rows, len(kept)) if k <= len(kept)] \
        if kept else []
    return (ptables.dump_columns(chosen), ptables.dump_parameters(table),
            ptables.dump_rows(chosen, wanted, page))


class _Dump(_Catalogue):
    job = "dump"

    def plan(self, params) -> list[Step]:
        return [Step("dump", f"{params.fields} of {', '.join(params.textfiles)}"
                     + (f", where {params.expr}" if params.expr != "yes" else ""),
                     why=WHY["dump"])]

    def execute(self, params) -> TaskResult:
        from ..core import ptools

        lines: list[str] = []
        for path in _files(params.textfiles):
            if _is_table(path, self.kind):
                columns, keywords, rows = _dump_table(path, params.fields, params.expr)
                if params.headers:
                    lines += columns + (keywords if params.parameters else [])
                lines += rows
            else:
                lines += ptools.dump(ptools.read_lines(path), params.fields, params.expr,
                                     params.headers, params.parameters)
        return TaskResult(steps=self.plan(params), stdout=_printed(lines))


def _printed(lines: list[str]) -> list[str]:
    return "".join(lines).rstrip("\n").split("\n") if lines else []


@register
class Txdump(_Dump):
    """IRAF's txdump: fields of the stars of text catalogues, printed in columns."""

    name = "txdump"
    kind = "tx"
    description = "Print chosen fields of a text photometry catalogue."
    Params = DumpParams


@register
class Pdump(_Dump):
    """IRAF's pdump: txdump for a text catalogue, tbdump for a table."""

    name = "pdump"
    description = "Print chosen fields of a photometry catalogue, text or table."
    Params = DumpParams


@register
class Tbdump(_Catalogue):
    """IRAF's tbdump: columns of a table, printed, with what describes them."""

    name = "tbdump"
    kind = "tb"
    description = "Print chosen columns of a photometry table."
    Params = TbdumpParams

    def plan(self, params: TbdumpParams) -> list[Step]:
        return [Step("dump", f"{params.columns or 'all columns'} of {', '.join(params.tables)}"
                     + (f", where {params.expr}" if params.expr != "yes" else ""),
                     why=WHY["dump"])]

    def execute(self, params: TbdumpParams) -> TaskResult:
        printed: list[str] = []
        kept: dict[str, list[str]] = {}
        for path in _files(params.tables):
            _is_table(path, self.kind)
            parts = _dump_table(path, params.columns, params.expr, params.rows,
                                params.pagwidth)
            for where, lines in zip((params.cdfile, params.pfile, params.datafile), parts,
                                    strict=True):
                if where.upper() == "STDOUT":
                    printed += lines
                elif where:
                    kept.setdefault(where, []).extend(lines)
        for where, lines in kept.items():
            Path(where).parent.mkdir(parents=True, exist_ok=True)
            Path(where).write_text("".join(lines), encoding="utf-8")
        return TaskResult(outputs=[Path(w) for w in kept], steps=self.plan(params),
                          stdout=_printed(printed) if printed or not kept else None)


# --------------------------------------------------------------------------- select

class SelectParams(TaskParams):
    infiles: list[str] = Field(..., description=_FILES)
    outfiles: str = _positional("The catalogues to write: one name for each, a directory "
                                "(ending in /) or %old%new%.")
    expr: str = _positional(_EXPR)


class _Select(_Catalogue):
    job = "select"
    Params = SelectParams

    def plan(self, params: SelectParams) -> list[Step]:
        return [Step("select", f"{params.expr}, from {', '.join(params.infiles)}",
                     why=WHY["select"]),
                Step("write", params.outfiles, why=WHY["write"])]

    def execute(self, params: SelectParams) -> TaskResult:
        from ..core import ptables, ptools

        def text(lines):
            out, count, kept = ptools.select(lines, params.expr)
            return out, {"stars": count, "kept": kept}

        def table(t):
            rows = ptables.select(t, params.expr)
            return t.take(rows), {"stars": len(t), "kept": len(rows)}

        result = self._rewrite(params, _files(params.infiles), params.outfiles, text, table,
                               lambda rows: {k: sum(r[k] for r in rows)
                                             for k in ("stars", "kept")})
        for row in result.data["rows"]:
            if row["stars"] and not row["kept"]:
                result.warnings.append(advice.warn(
                    f"no star of {row['file']} passes '{params.expr}'",
                    "look at the values with pdump; the catalogue written has only a header"))
        return result


@register
class Txselect(_Select):
    """IRAF's txselect: the stars of a text catalogue an expression is true for."""

    name = "txselect"
    kind = "tx"
    description = "Keep the stars of a text catalogue that pass an expression."


@register
class Tbselect(_Select):
    """IRAF's tbselect: the rows of a table an expression is true for."""

    name = "tbselect"
    kind = "tb"
    description = "Keep the rows of a photometry table that pass an expression."


@register
class Pselect(_Select):
    """IRAF's pselect: txselect for a text catalogue, tbselect for a table."""

    name = "pselect"
    description = "Keep the stars of a catalogue, text or table, that pass an expression."


# ----------------------------------------------------------------------------- sort

class SortParams(TaskParams):
    infiles: list[str] = Field(..., description=_FILES)
    field: str = _positional("Field to sort on, as in mag[1]. For a table, several are "
                             "allowed, the first one first.")
    ascend: bool = Field(True, description="Smallest first. --no-ascend is largest first, "
                                           "INDEF before everything.")
    output: str = Field("", description=_OUTPUT)


class _Sort(_Catalogue):
    job = "sort"
    Params = SortParams

    def plan(self, params: SortParams) -> list[Step]:
        way = "smallest first" if params.ascend else "largest first"
        return [Step("sort", f"{', '.join(params.infiles)} on {params.field}, {way}",
                     why=WHY["sort"]),
                Step("write", params.output or "this run's directory", why=WHY["write"])]

    def execute(self, params: SortParams) -> TaskResult:
        from ..core import ptables, ptools

        def text(lines):
            out, count = ptools.sort(lines, params.field, params.ascend)
            return out, {"stars": count}

        def table(t):
            return ptables.sort(t, params.field, params.ascend), {"stars": len(t)}

        return self._rewrite(params, _files(params.infiles), params.output, text, table,
                             _stars)


def _stars(rows: list[dict]) -> dict:
    return {"files": len(rows), "stars": sum(r["stars"] for r in rows)}


@register
class Txsort(_Sort):
    """IRAF's txsort: the stars of a text catalogue in the order of a field."""

    name = "txsort"
    kind = "tx"
    description = "Sort a text photometry catalogue on a field."


@register
class Tbsort(_Sort):
    """IRAF's tbsort: the rows of a table in the order of one column or several."""

    name = "tbsort"
    kind = "tb"
    description = "Sort a photometry table on its columns."


@register
class Psort(_Sort):
    """IRAF's psort: txsort for a text catalogue, tbsort for a table."""

    name = "psort"
    description = "Sort a photometry catalogue, text or table, on a field."


# ------------------------------------------------------------------------- renumber

class RenumberParams(TaskParams):
    infiles: list[str] = Field(..., description=_FILES)
    idoffset: int = Field(0, description="Added to the numbers: 100 starts at 101.")
    id: str = Field("ID", description="Field that has the number.")
    output: str = Field("", description=_OUTPUT)


class _Renumber(_Catalogue):
    job = "renumber"
    Params = RenumberParams

    def plan(self, params: RenumberParams) -> list[Step]:
        return [Step("renumber", f"{params.id} of {', '.join(params.infiles)}, from "
                     f"{params.idoffset + 1}", why=WHY["renumber"]),
                Step("write", params.output or "this run's directory", why=WHY["write"])]

    def execute(self, params: RenumberParams) -> TaskResult:
        from ..core import ptables, ptools

        def text(lines):
            out, count = ptools.renumber(lines, params.idoffset, params.id)
            return out, {"stars": count}

        def table(t):
            t.column(params.id)
            return ptables.calc(t, params.id, f"rownum + ({params.idoffset})"), \
                {"stars": len(t)}

        return self._rewrite(params, _files(params.infiles), params.output, text, table,
                             _stars)


@register
class Txrenumber(_Renumber):
    """IRAF's txrenumber: the stars of a text catalogue numbered in order."""

    name = "txrenumber"
    kind = "tx"
    description = "Number the stars of a text catalogue in order."


@register
class Tbrenumber(_Renumber):
    """IRAF's tbrenumber: the rows of a table numbered in order."""

    name = "tbrenumber"
    kind = "tb"
    description = "Number the rows of a photometry table in order."


@register
class Prenumber(_Renumber):
    """IRAF's prenumber: txrenumber for a text catalogue, tbrenumber for a table."""

    name = "prenumber"
    description = "Number the stars of a catalogue, text or table, in order."


# ----------------------------------------------------------------------------- calc

class CalcParams(TaskParams):
    infiles: list[str] = Field(..., description=_FILES)
    field: str = _positional("Field to write over, as in mag[1]. In a table, a name that is "
                             "not there is a new column.")
    value: str = _positional("Its new value, an expression on the others: 'mag[1] - 0.12'. "
                             "sin and the like take degrees in a text catalogue and radians "
                             "in a table, as in IRAF.")
    output: str = Field("", description=_OUTPUT)


class _Calc(_Catalogue):
    job = "calc"
    Params = CalcParams

    def plan(self, params: CalcParams) -> list[Step]:
        return [Step("calc", f"{params.field} = {params.value}, in "
                     f"{', '.join(params.infiles)}", why=WHY["calc"]),
                Step("write", params.output or "this run's directory", why=WHY["write"])]

    def execute(self, params: CalcParams) -> TaskResult:
        from ..core import ptables, ptools

        def text(lines):
            out, count = ptools.calc(lines, params.field, params.value)
            return out, {"stars": count, "indef": 0}

        def table(t):
            t = ptables.calc(t, params.field, params.value)
            return t, {"stars": len(t), "indef": int(t.column(params.field).null.sum())}

        return self._rewrite(params, _files(params.infiles), params.output, text, table,
                             _stars)


@register
class Txcalc(_Calc):
    """IRAF's txcalc: a field of a text catalogue from an expression on the others."""

    name = "txcalc"
    kind = "tx"
    description = "Compute a field of a text photometry catalogue."


@register
class Tbcalc(_Calc):
    """IRAF's tbcalc: a column of a table, an old or a new one, from an expression."""

    name = "tbcalc"
    kind = "tb"
    description = "Compute a column of a photometry table."


@register
class Pcalc(_Calc):
    """IRAF's pcalc: txcalc for a text catalogue, tbcalc for a table."""

    name = "pcalc"
    description = "Compute a field of a photometry catalogue, text or table."


# --------------------------------------------------------------------------- concat

class ConcatParams(TaskParams):
    infiles: list[str] = Field(..., description=_FILES)
    outfile: Path = _positional("The catalogue to write.")
    task: str = Field("TASK", description="Parameter that says which task wrote a file: it "
                                          "has to be the same in all.")


class _Concat(_Catalogue):
    job = "concat"
    Params = ConcatParams

    def plan(self, params: ConcatParams) -> list[Step]:
        return [Step("concat", ", ".join(params.infiles), why=WHY["concat"]),
                Step("write", str(params.outfile))]

    def execute(self, params: ConcatParams) -> TaskResult:
        from ..core import ptables, ptools

        files = _files(params.infiles)
        tables = [_is_table(f, self.kind) for f in files]
        if any(tables) and not all(tables):
            advice.fail("some of the catalogues are text and some are tables",
                        "make tables of the text ones with pconvert")
        name = params.outfile
        if all(tables):
            what = ptables.concat([ptables.read(f) for f in files], [str(f) for f in files],
                                  params.task)
            [name] = _named(str(name), files[:1], [True])
            ptables.write(name, what)
            stars = len(what)
        else:
            lines = ptools.concat(files, params.task)
            name.parent.mkdir(parents=True, exist_ok=True)
            ptools.write_lines(name, lines)
            keys = ptools.Keys()
            stars = sum(kind == "record" for kind, _ in ptools.records(lines, keys))
        steps = self.plan(params)
        steps[0].measured = {"files": len(files), "stars": stars}
        return TaskResult(outputs=[name], steps=steps)


@register
class Txconcat(_Concat):
    """IRAF's txconcat: text catalogues of one task, one after the other."""

    name = "txconcat"
    kind = "tx"
    description = "Join text photometry catalogues of the same task."


@register
class Tbconcat(_Concat):
    """IRAF's tbconcat: photometry tables of one task, one after the other."""

    name = "tbconcat"
    kind = "tb"
    description = "Join photometry tables of the same task."


@register
class Pconcat(_Concat):
    """IRAF's pconcat: txconcat for text catalogues, tbconcat for tables."""

    name = "pconcat"
    description = "Join photometry catalogues, text or tables, of the same task."


# ----------------------------------------------------------------- pconvert, istable

class PconvertParams(TaskParams):
    textfile: Path = Field(..., description="The text catalogue.")
    table: Path = _positional("The table to write: .fits, or .ecsv, which is text.")
    fields: str = Field("*", description="Fields to convert; * is all.",
                        json_schema_extra={"positional": True})
    expr: str = Field("yes", description=_EXPR)
    append: bool = Field(False, description="Add the stars to a table that exists, in the "
                                            "columns it has.")


@register
class Pconvert(_Catalogue):
    """IRAF's pconvert: a text catalogue as a table, for the tb tasks, astropy or TOPCAT."""

    name = "pconvert"
    kind = "tx"
    description = "Make a FITS or ECSV table of a text photometry catalogue."
    Params = PconvertParams

    def plan(self, params: PconvertParams) -> list[Step]:
        return [Step("convert", f"{params.fields} of {params.textfile}", why=WHY["convert"]),
                Step("write", f"{params.table}{', appended' if params.append else ''}")]

    def execute(self, params: PconvertParams) -> TaskResult:
        from ..core import ptables, ptools

        [source] = _files([str(params.textfile)])
        _is_table(source, self.kind)
        table = ptables.convert(ptools.read_lines(source), params.fields, params.expr)
        steps, warnings = self.plan(params), []
        steps[0].measured = {"stars": len(table), "columns": len(table.columns)}
        [name] = _named(str(params.table), [source], [True])
        if params.append:
            if not name.exists():
                advice.fail(f"there is no table {name} to append to",
                            "leave --append out to make it", FileNotFoundError)
            table, left = ptables.append(ptables.read(name), table)
            if left:
                named = ", ".join(left[:6]) + (f" (+{len(left) - 6})" if left[6:] else "")
                warnings.append(advice.warn(
                    f"{name} has no column for {named}: they were left out",
                    "a catalogue with one aperture has MAG, and with several MAG[1]; make a "
                    "table of its own if they do not match"))
        ptables.write(name, table)
        return TaskResult(outputs=[name], steps=steps, warnings=warnings)


class IstableParams(TaskParams):
    infile: list[str] = Field(..., description=_FILES)


@register
class Istable(_Catalogue):
    """IRAF's istable: whether a file is a table, a text catalogue or neither. IRAF's leaves
    the answer in its parameters; this one prints it."""

    name = "istable"
    description = "Say whether a file is a photometry table, a text catalogue or neither."
    Params = IstableParams

    def plan(self, params: IstableParams) -> list[Step]:
        return [Step("look", ", ".join(params.infile),
                     why="The first line of a text catalogue is #K IRAF, and a table is FITS "
                         "or ECSV: what is inside counts, not the name.")]

    def execute(self, params: IstableParams) -> TaskResult:
        files = _files(params.infile)
        found: list[Literal["text", "table", "other"]] = [_what(f) for f in files]
        return TaskResult(steps=self.plan(params), data={"kind": found},
                          stdout=[f"{f} {what}" for f, what in zip(files, found, strict=True)])
