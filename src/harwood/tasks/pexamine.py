"""pexamine -- look at a photometry catalogue and edit it, on a plot of its columns and on the
image; and pttest, IRAF's test of the whole ptools package.

From noao/digiphot/ptools. What the keys do is core.pexamine's.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult
from .ptools import PACKAGE, _is_table, _named

TEST = Path(__file__).resolve().parent.parent / "data" / "iraf" / "ptoolstest"

WHY = {
    "plot": "One quantity against another shows what a table hides: the error against the "
            "magnitude is a narrow band, and a star off it was measured badly -- a "
            "neighbour, a cosmic ray, the edge of the image.",
    "image": "With the image, a strange point can be looked at: its profile, its surface and "
             "its pixels say why it is strange before it is thrown away.",
    "edit": "A star is marked first (d, or a side of the plot at a time) and deleted by f. "
            "Marked and not deleted, it stays in the catalogue.",
    "write": "Two new catalogues, the stars kept and the ones deleted; the input is not "
             "changed.",
    "pttest": "Every task of ptools runs on two of IRAF's own catalogues, and what they write "
              "goes to one log, to compare with IRAF's.",
}


class PexamineParams(TaskParams):
    input: Path = Field(..., description="The catalogue: text, of phot, allstar and the like, "
                                         "or a table.")
    output: str = Field("", description="The catalogue without the deleted stars. Left out, "
                                        "this run's own directory; IRAF then writes none.",
                        json_schema_extra={"positional": True})
    image: str = Field("", description="The image it was measured on, for the keys r, s, c "
                                       "and m and for marking stars on it.")
    deletions: str = Field("", description="Write the deleted stars to this catalogue.")
    photcolumns: str = Field("daophot", description="Columns to read: daophot, apphot, or a "
                                                    "list of names; 20 at most.")
    xcolumn: str = Field("mag", description="Column on the x axis.")
    ycolumn: str = Field("merr", description="Column on the y axis.")
    hcolumn: str = Field("mag", description="Column of the histogram.")
    xposcolumn: str = Field("xcenter", description="Column with x on the image.")
    yposcolumn: str = Field("ycenter", description="Column with y on the image.")
    usercolumns: str = Field("", description="More columns to read, as in sum,flux.")
    max_nstars: int = Field(5000, ge=1, description="Most stars to read. The others stay in "
                                                    "the catalogue.")
    first_star: int = Field(1, ge=1, description="First star to read.")
    match_radius: float = Field(2.0, gt=0, description="How near the image's cursor a star "
                                                       "has to be, in pixels.")
    set: list[str] = Field([], description="Parameters of the plots, as plot.name=value: "
                                           "xyplot.x1=15, histplot.nbins=20. The plots are "
                                           "xyplot, histplot, radplot, surfplot and cntrplot.")
    gcommands: str = Field("", description="Read the plot's cursor from this file, lines 'x y "
                                           "1 key', instead of opening the window.")
    icommands: str = Field("", description="The same for the image's cursor, used after an i.")
    graphs: str = Field("", description="Write every plot drawn, as SVG: name_1.svg, "
                                        "name_2.svg... Left out, with a cursor file the last "
                                        "one is written in this run's directory.")


@register
class Pexamine(Task[PexamineParams]):
    """IRAF's pexamine: plots of a catalogue's columns and of the image around its stars, and
    the stars deleted at the cursor. The same keys and the same plots as IRAF 2.18's."""

    name = "pexamine"
    package = PACKAGE
    description = "Examine a photometry catalogue on plots and delete stars from it."
    Params = PexamineParams

    def plan(self, params: PexamineParams) -> list[Step]:
        steps = [Step("plot", f"{params.ycolumn} against {params.xcolumn}, from "
                      f"{params.input}", why=WHY["plot"])]
        if params.image:
            steps.append(Step("image", params.image, why=WHY["image"]))
        return [*steps, Step("edit", params.gcommands or "at the cursor", why=WHY["edit"]),
                Step("write", params.output or "this run's directory", why=WHY["write"])]

    def execute(self, params: PexamineParams) -> TaskResult:
        import numpy as np

        from ..core import images, output, pexamine

        if not params.input.is_file():
            advice.fail(f"catalogue '{params.input}' does not exist", "check its name",
                        FileNotFoundError)
        table = _is_table(params.input, "p")
        data = None
        if params.image:
            data = images.read(params.image)[0]
            if data.ndim != 2:
                advice.fail(f"{params.image} has {data.ndim} dimensions, and pexamine takes "
                            "an image of two", "name a plane, as in cube.fits[*,*,1]")
        cursors = [_cursor(params.gcommands), _cursor(params.icommands)]
        session = pexamine.Session(
            params.input, data, params.image, params.photcolumns, params.usercolumns,
            params.xcolumn, params.ycolumn, params.hcolumn, params.xposcolumn,
            params.yposcolumn, params.max_nstars, params.first_star, params.match_radius,
            pexamine.settings(_pairs(params.set)),
            use_display=data is not None or bool(params.icommands))
        files: list[Path] = []
        warnings: list = []
        interactive = not (params.gcommands or params.icommands)
        if interactive:
            _window(session, params.input)
        else:
            pexamine.drive(session, *cursors)
            if not session.ended:
                warnings.append(advice.warn(
                    "the cursor file ended without e or q, so no catalogue was written",
                    "end it with a line '0 0 1 e'"))
        marked = int(np.sum(session.flags == pexamine.MARK))
        deleted = int(np.sum(session.flags == pexamine.DELETE))
        wanted = session.ended == "exit"
        if wanted and marked:
            warnings.append(advice.warn(
                f"{marked} stars were marked and not deleted: they are still in the "
                "catalogue", "press f before e to delete what is marked"))
        if wanted and (deleted or params.output):
            [name] = _named(params.output, [params.input], [table])
            name.parent.mkdir(parents=True, exist_ok=True)
            session.catalogue.write(name, session.flags, session.first, False)
            files.append(name)
        elif wanted:
            warnings.append(advice.note("no star was deleted, so nothing was written",
                                        "d marks the star nearest the cursor, and f deletes "
                                        "what is marked"))
        if wanted and params.deletions:
            [name] = _named(params.deletions, [params.input], [table])
            name.parent.mkdir(parents=True, exist_ok=True)
            session.catalogue.write(name, session.flags, session.first, True)
            files.append(name)
        if interactive and files:
            for cursor, lines in session.typed.items():
                if lines:
                    path = output.named_for(files[0], f".{cursor}.cur")
                    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    files.append(path)
        files += _graphs(session, params.graphs, params.input, last=not interactive)
        steps = self.plan(params)
        steps[0].measured = {"stars": session.stars}
        edit = next(s for s in steps if s.action == "edit")
        edit.measured = {"deleted": deleted if wanted else 0}
        return TaskResult(outputs=files, steps=steps, warnings=warnings,
                          data={"text": session.out.replace("\a", "").splitlines(),
                                "deleted": deleted if wanted else 0,
                                "kept": session.catalogue.count - (deleted if wanted else 0)})


def _cursor(name: str) -> list:
    from ..core import pexamine

    if not name:
        return []
    if not Path(name).is_file():
        advice.fail(f"cursor file '{name}' does not exist",
                    "write 'x y 1 key' lines in it, or leave the cursor files out for the "
                    "window", FileNotFoundError)
    return pexamine.read_cursor(name)


def _pairs(items: list[str]) -> dict[str, object]:
    out: dict[str, object] = {}
    for item in items:
        for piece in item.split(","):
            name, equals, value = piece.partition("=")
            if not equals:
                advice.fail(f"'{piece}' is not plot.name=value",
                            "write it as in --set histplot.nbins=20")
            out[name.strip()] = value.strip()
    return out


def _window(session, path: Path) -> None:
    from ..core import display

    if display._autodetect() != "native":
        advice.fail("pexamine needs the window for its cursors",
                    "run it where there is a screen, or give the keys in files with "
                    "--gcommands and --icommands")
    from ..viewer import pexamine_panel

    pexamine_panel.run(session, f"pexamine · {path.name}")


def _graphs(session, name: str, source: Path, last: bool) -> list[Path]:
    from ..core import output

    if name:
        base = name[:-4] if name.lower().endswith(".svg") else name
        return [frame.graph().write(f"{base}_{k}.svg")
                for k, frame in enumerate(session.frames, 1)]
    if last and session.frames:
        return [session.frames[-1].graph().write(
            output.directory("pexamine") / f"{source.name}.svg")]
    return []


# --------------------------------------------------------------------------- pttest

class PttestParams(TaskParams):
    rootname: str = Field(..., description="Beginning of the names of the files it writes.")
    ptlogfile: str = Field("", description="The log. Left out, rootname.log.")
    ptplotfile: str = Field("", description="Beginning of the names of pexamine's plots, in "
                                            "SVG. Left out, rootname.plot.")


FIELDS = "id,xcenter,ycenter,msky,mag[1]"
_DUMPED = "DUMPING FIELDS ID, XCENTER, YCENTER, MSKY AND MAG[1]"
_COLUMNS = "DUMPING COLUMNS ID, XCENTER, YCENTER, MKSKY, and MAG[1]"


@register
class Pttest(Task[PttestParams]):
    """IRAF's pttest: ptools' tasks run on IRAF's two test catalogues, their results in one
    log, the same as IRAF's. IRAF 2.18's own stops half way, at a table that its istable does
    not take for one."""

    name = "pttest"
    package = PACKAGE
    description = "Run the ptools package on IRAF's test catalogues."
    Params = PttestParams

    def plan(self, params: PttestParams) -> list[Step]:
        return [Step("pttest", "test1.dat and test2.dat of ptools$test", why=WHY["pttest"]),
                Step("write", params.ptlogfile or f"{params.rootname}.log")]

    def execute(self, params: PttestParams) -> TaskResult:
        import shutil

        root = params.rootname
        log = Path(params.ptlogfile or f"{root}.log")
        plots = params.ptplotfile or f"{root}.plot"
        first, second = Path(f"{root}.txt.1"), Path(f"{root}.txt.2")
        table = Path(f"{root}.tbl.1.fits")
        for path in (log, first, second, table):
            if path.exists():
                advice.fail(f"{path} already exists", "give another rootname, or delete it")
        log.parent.mkdir(parents=True, exist_ok=True)
        first.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(TEST / "test1.dat", first)
        shutil.copyfile(TEST / "test2.dat", second)
        run = _Pttest(root, f"{plots}")
        try:
            run.text(first, "FIRST", "mag[1] <= 18.0")
            run.text(second, "SECOND", "mag[1] >= 11.5")
            run.convert(first, table)
            run.tables(table)
            run.pexamine(first, "FIRST TEXT FILE")
            run.pexamine(table, "TABLE FILE")
        finally:
            for path in (first, second, table, *run.scratch):
                path.unlink(missing_ok=True)
        log.write_text("".join(run.parts), encoding="utf-8", newline="\n")
        steps = self.plan(params)
        steps[0].measured = {"tests": run.count}
        return TaskResult(outputs=[log, *run.files], steps=steps, data={"text": run.said})


class _Pttest:
    """The log as it is written, and the files left on the way."""

    def __init__(self, root: str, plots: str) -> None:
        self.root, self.plots = root, plots
        self.parts = ["INITIALIZE THE PTOOLS PACKAGE\n\n"]
        self.said = ["INITIALIZE THE PTOOLS PACKAGE"]
        self.files: list[Path] = []
        self.scratch: set[Path] = set()
        self.count = 0

    def title(self, *lines: str, gap: bool = True) -> None:
        self.said.append(lines[0])
        self.parts.append(("\n" if gap else "") + "\n".join(lines) + "\n\n")

    def new(self, name: str) -> Path:
        path = Path(f"{self.root}.{name}")
        self.scratch.add(path)
        path.unlink(missing_ok=True)
        return path

    def task(self, name: str, printed: bool = False, **kw):
        from ..core.registry import get_task

        self.count += 1
        result = get_task(name).run(kw)
        if printed:
            self.parts.append("".join(f"{line}\n" for line in result.stdout or []))
        return result

    def file(self, path: Path) -> None:
        self.parts.append(path.read_text(encoding="utf-8"))

    def text(self, path: Path, which: str, expr: str) -> None:
        import shutil

        self.title(f"COPY THE {which} TEST FILE TO THE LOG FILE", gap=which != "FIRST")
        self.file(path)
        after = f"({which} TEXT FILE)"
        if which == "FIRST":
            for task in ("txconcat", "pconcat"):
                self.title(f"TESTING THE {task.upper()} TASK {after}",
                           "    APPENDING THE FIRST TEXT FILE TO ITSELF")
                out = self.new("app.1")
                self.task(task, infiles=[str(path), str(path)], outfile=str(out))
                self.file(out)
        for task in ("txdump", "pdump"):
            self.title(f"TESTING THE {task.upper()} TASK {after}", _DUMPED)
            self.task(task, printed=True, **self.dump(task, path, FIELDS))
        for task in ("txselect", "pselect"):
            self.title(f"TESTING THE {task.upper()} TASK {after}",
                       f"SELECTING RECORDS WITH {expr.upper()}")
            out = self.new("sel.1")
            self.task(task, infiles=[str(path)], outfiles=str(out), expr=expr)
            self.file(out)
        sorted_ = {}
        for k, task in enumerate(("txsort", "psort"), 1):
            self.title(f"TESTING THE {task.upper()} TASK {after}", "SORTING ON COLUMN MAG[1]")
            sorted_[k] = self.new(f"srt.{k}")
            shutil.copyfile(path, sorted_[k])
            self.task(task, infiles=[str(sorted_[k])], field="MAG[1]", output=str(sorted_[k]))
            self.file(sorted_[k])
        for k, task in enumerate(("txrenumber", "prenumber"), 1):
            self.title(f"TESTING THE {task.upper()} TASK {after}", "RENUMBERING ON COLUMN ID")
            self.task(task, infiles=[str(sorted_[k])], output=str(sorted_[k]))
            self.file(sorted_[k])

    @staticmethod
    def dump(task: str, path: Path, fields: str) -> dict:
        from ..core.registry import get_task

        key = next(n for n in ("textfiles", "tables", "infiles")
                   if n in get_task(task).Params.model_fields)
        more = {"pagwidth": 158} if task == "tbdump" else {}
        return {key: [str(path)], "fields" if "fields" in get_task(task).Params.model_fields
                else "columns": fields, **more}

    def convert(self, path: Path, table: Path) -> None:
        self.title("TESTING THE PCONVERT TASK (FIRST TEXT FILE)",
                   "CREATING TABLE FILE BY CONVERTING ALL COLUMNS")
        self.task("pconvert", textfile=str(path), table=str(table))

    def tables(self, table: Path) -> None:
        import shutil

        fields = FIELDS.upper()
        for task, what in (("concat", "APPENDING TABLE FILE TO ITSELF"),
                           ("select", "SELECTING RECORDS WITH MAG[1] <= 18.0"),
                           ("sort", "SORTING ON COLUMN MAG[1]"),
                           ("renumber", "RENUMBERING ON COLUMN ID")):
            for kind in ("tb", "p"):
                self.title(f"TESTING THE {kind.upper()}{task.upper()}/{kind.upper()}DUMP "
                           "TASKS", what, _COLUMNS)
                if task == "concat":
                    out = self.new("app.1.fits")
                    self.task(kind + task, infiles=[str(table)] * 2, outfile=str(out))
                elif task == "select":
                    out = self.new("sel.1.fits")
                    self.task(kind + task, infiles=[str(table)], outfiles=str(out),
                              expr="mag[1] <= 18.0")
                else:
                    out = Path(f"{self.root}.srt.{kind}.fits")
                    if task == "sort":
                        out = self.new(f"srt.{kind}.fits")
                        shutil.copyfile(table, out)
                        self.task(kind + task, infiles=[str(out)], field="MAG[1]",
                                  output=str(out))
                    else:
                        self.task(kind + task, infiles=[str(out)], output=str(out))
                self.task(kind + "dump", printed=True, **self.dump(kind + "dump", out, fields))

    def pexamine(self, path: Path, what: str) -> None:
        self.title(f"TESTING THE PEXAMINE TASK ({what})",
                   "DUMPING THE RESULTS TO THE PLOT FILE")
        name = f"{self.plots}.{'text' if 'TEXT' in what else 'table'}"
        self.files += self.task(
            "pexamine", input=str(path), gcommands=str(TEST / "gcommands.dat"),
            icommands=str(TEST / "icommands.dat"), graphs=name,
            set=["xyplot.x1=16", "xyplot.x2=20", "xyplot.y1=0", "xyplot.y2=0.5",
                 "histplot.z1=16", "histplot.z2=20", "histplot.nbins=8"]).outputs
