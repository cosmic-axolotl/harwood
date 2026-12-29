"""nproto's alignment of an infrared mosaic.

``iralign``     the frames of irmosaic's grid moved until they overlap as in the sky
``irmatch1d``   the same, and their levels matched, each to the one taken before it
``irmatch2d``   the same, matched along the rows and then across them
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult, format_field, uncertainty_field

WHY = {
    "coords": "The same star seen in two neighbouring frames says how far one is from the "
              "other. The shifts are added up from each frame to the reference one, so an "
              "error in one pair moves every frame beyond it.",
    "shifts": "One step between columns and one between rows is right when the telescope "
              "moved evenly; what it missed by stays in the mosaic.",
    "file": "The shifts are taken as they are, a line for each frame in the order they were "
            "placed.",
    "along": "Two frames that share a piece of sky should have one level there. The "
             "difference of their medians is added to the later one, frame after frame in "
             "the order they were taken, so errors add up along the way.",
    "both": "The levels are matched along each row in the order the frames were taken, and "
            "then across the rows, frame by frame.",
    "place": "Each frame goes on its place by whole pixels, and the fraction that is left is "
             "interpolated. Where frames overlap the later one stays on top; they are not "
             "averaged.",
}


class IralignParams(TaskParams):
    input: str = Field(..., description="The mosaic irmosaic made.",
                       json_schema_extra={"positional": True})
    output: str = Field(..., description="The aligned image.",
                        json_schema_extra={"positional": True})
    database: str = Field(..., description="The database irmosaic wrote.",
                          json_schema_extra={"positional": True})
    coords: str = Field("", description="With --alignment coords, a text file with pairs of "
                                        "lines: x and y of a star in one frame, then in the "
                                        "one next to it, in the mosaic's pixels. With file, "
                                        "the x and y shift of each frame, and what to add to "
                                        "it.",
                        json_schema_extra={"positional": True})
    alignment: Literal["coords", "shifts", "file"] = Field(
        "coords", description="Where the shifts come from: stars in two frames, one --xshift "
                              "and --yshift for all, or a file.")
    xshift: float = Field(0.0, description="Pixels two neighbouring columns of frames share, "
                                           "with --alignment shifts.")
    yshift: float = Field(0.0, description="Pixels two neighbouring rows of frames share, "
                                           "with --alignment shifts.")
    nxrsub: int | None = Field(None, description="Column of the grid with the frame that does "
                                                 "not move. The middle one if left out.")
    nyrsub: int | None = Field(None, description="Row of the grid with the frame that does "
                                                 "not move. The middle one if left out.")
    xref: int = Field(0, description="Pixels to move the reference frame along x, and "
                                     "everything with it.")
    yref: int = Field(0, description="Pixels to move the reference frame along y, and "
                                     "everything with it.")
    trimlimits: str = Field("[1:1,1:1]", description="How many pixels of each frame to leave "
                                                     "out: '[left:right,below:above]'.")
    nimcols: int | None = Field(None, description="Columns of the output, if more than the "
                                                  "input's.")
    nimlines: int | None = Field(None, description="Lines of the output, if more than the "
                                                   "input's.")
    oval: float | None = Field(None, description="The value where there is no frame. The "
                                                 "database's if left out.")
    interpolant: Literal["nearest", "linear", "poly3", "poly5", "spline3"] = Field(
        "linear", description="How to interpolate between pixels.")
    verbose: bool = Field(True, description="Say where each frame went, its shift and what "
                                            "was added to it.")
    uncertainty: Literal["VAR", "ERR", "UNCERT"] = uncertainty_field()
    format: Literal["harwood", "iraf"] = format_field()


class IrmatchParams(IralignParams):
    match: str = Field("*", description="The frames whose level is matched, by the order they "
                                        "were placed: '1-3,5-9'. '*' is all, '' none.")


def _lines(name: str, option: str, fix: str) -> list[str]:
    if not name:
        advice.fail(f"no text file given in --{option}", fix)
    try:
        return Path(name).read_text(encoding="utf-8").splitlines()
    except OSError as error:
        advice.fail(f"Cannot open file ({name}): {error.strerror}", fix)


def _shifts(params, grid, notes: list):
    """(x, y, level) of each frame."""
    from ..core import iralign

    if params.alignment == "file":
        return iralign.read_shifts(
            _lines(params.coords, "coords",
                   "give the file of shifts after the database"), grid)
    if params.alignment == "shifts":
        links = iralign.even_links(grid, params.xshift, params.yshift)
    else:
        links = iralign.read_links(
            _lines(params.coords, "coords",
                   "give the file of coordinates after the database, or use "
                   "--alignment shifts"), grid)
        if links.ignored:
            notes.append(advice.warn(
                f"{len(links.ignored)} pair(s) of coordinates not used, the first at line "
                f"{links.ignored[0]}: the two frames are not side by side, or are equally far "
                "from the reference one",
                "check that the lines go two by two, a star in one frame and then in its "
                "neighbour"))
    return [(*iralign.total_shift(links, grid, *grid.place(n)), 0.0)
            for n in range(1, len(grid) + 1)]


def _reference(params, grid, notes: list) -> None:
    """ir_params: the frame that does not move, the middle one unless the grid has it."""
    for option, size, attribute in (("nxrsub", grid.nx, "xr"), ("nyrsub", grid.ny, "yr")):
        given = getattr(params, option)
        middle = (size + 1) // 2
        if given is not None and not 1 <= given <= size:
            notes.append(advice.warn(
                f"--{option} {given} is not in a grid of {grid.nx} x {grid.ny}: {middle} used",
                f"give a number from 1 to {size}"))
            given = None
        setattr(grid, attribute, given or middle)
    grid.xref, grid.yref = params.xref, params.yref
    if params.oval is not None:
        grid.oval = params.oval


def _size(params, shape, notes: list) -> tuple[int, int]:
    """nimlines and nimcols, where they are larger than the input."""
    out = []
    for option, size in (("nimlines", shape[0]), ("nimcols", shape[1])):
        given = getattr(params, option)
        if given is not None and given < size:
            notes.append(advice.warn(
                f"--{option} {given} is less than the input's {size}, which stays",
                "cut the output with imcopy and a section"))
        out.append(max(given or 0, size))
    return out[0], out[1]


def _numbers(numbers) -> str:
    text = ", ".join(str(n) for n in numbers[:12])
    return text + (", ..." if len(numbers) > 12 else "")


class _Alignment(Task):
    """What the three tasks share."""

    package = "nproto"

    def _match_step(self, params) -> list[Step]:
        return []

    def _levels(self, params, data, grid, places, shifts, notes: list):
        return None

    def plan(self, params) -> list[Step]:
        said = {"coords": params.coords, "file": params.coords,
                "shifts": f"{params.xshift:g}, {params.yshift:g}"}[params.alignment]
        return [Step("shifts", f"{params.alignment}: {said}", why=WHY[params.alignment]),
                *self._match_step(params),
                Step("place", f"{params.interpolant}, trimmed by {params.trimlimits}",
                     why=WHY["place"])]

    def execute(self, params) -> TaskResult:
        from ..core import dq, images, iralign, msi
        from .irred import _real, _save, _target, _type

        spec = images.parse(params.input)
        data, header, var, quality = _real(spec)
        if data.ndim != 2:
            advice.fail(f"{params.input} is not a 2-D image", "give the mosaic irmosaic made")
        target = _target(params.output)
        notes: list = []
        name = spec.path.name
        try:
            grid = iralign.read_grid(
                _lines(params.database, "database", "give the database irmosaic wrote"),
                [params.input, name, spec.path.stem, str(spec.path)])
            height, width = data.shape
            if (grid.nx - 1) * (grid.ncols - grid.xoverlap) + grid.ncols > width \
                    or (grid.ny - 1) * (grid.nrows - grid.yoverlap) + grid.nrows > height:
                advice.fail(f"{params.input} has {width} x {height} pixels, and the "
                            f"database's grid needs more: {grid.nx} x {grid.ny} frames of "
                            f"{grid.ncols} x {grid.nrows}",
                            "give the database that was written with it")
            if max(grid.xoverlap, grid.yoverlap) > 0:
                notes.append(advice.warn(
                    "irmosaic put these frames on top of one another, and the pixels below "
                    "are lost: the edges and the levels of the frames may be wrong",
                    "make the mosaic again with --nxoverlap -1 and --nyoverlap -1"))
            _reference(params, grid, notes)
            trim = iralign.trims(params.trimlimits, grid)
            shifts = _shifts(params, grid, notes)
            places = iralign.frames(grid, [(x, y) for x, y, _ in shifts])
            level = self._levels(params, data, grid, places, shifts, notes)
            done = iralign.align(data, var, quality, grid, places, level, params.interpolant,
                                 trim, _size(params, data.shape, notes),
                                 (name, target.name), dq.NO_DATA)
        except msi.MsiError:
            advice.fail(f"frames of {grid.ncols} x {grid.nrows} pixels are too small for "
                        f"{params.interpolant}", "use --interpolant linear")
        if done.missing:
            notes.append(advice.warn(
                f"{len(done.missing)} frame(s) fell off the image: {_numbers(done.missing)}",
                "give a larger --nimcols and --nimlines, or move the reference frame with "
                "--xref and --yref"))
        written, more = _save(target, done.pixels, header, done.var, done.quality, params,
                              f"{self.name}: {params.input}, {grid.nx} x {grid.ny} frames, "
                              f"{params.alignment}", _type(spec))
        return TaskResult(outputs=written, steps=self.plan(params),
                          warnings=[*notes, *more],
                          data={"text": done.said} if params.verbose
                          else {"images": len(grid)},
                          history=[f"{self.name}: {len(grid)} frames"])


class _Matching(_Alignment):
    def _wanted(self, params, grid) -> set[int]:
        from ..core import odrecords

        text, total = params.match.strip(), len(grid)
        if not text:
            return set()
        if text.startswith("*"):
            return set(range(1, total + 1))
        try:
            triples, _ = odrecords.decode_ranges(text)
        except ValueError:
            advice.fail("Cannot decode list of rasters to be intensity matched.",
                        f"--match {text}: write it as '1-3,5-9', or '*' for all")
        return {n for a, b, s in triples for n in range(a, min(b, total) + 1, s)}

    def _levels(self, params, data, grid, places, shifts, notes: list):
        wanted = self._wanted(params, grid)
        if params.alignment == "file":
            return [level for _, _, level in shifts]
        level, apart = self._matched(data, grid, places, wanted)
        if apart and wanted:
            notes.append(advice.warn(
                f"no overlap with a neighbour for frame(s) {_numbers(apart)}: their level "
                "could not be matched to it", "check the shifts"))
        return level


@register
class Iralign(_Alignment):
    """IRAF's iralign, from noao/nproto/ir/iralign.x and irlinks.x. Checked pixel for pixel
    against IRAF 2.18."""

    name = "iralign"
    description = "Move the frames of a mosaic until they overlap as they do in the sky."
    Params = IralignParams


@register
class Irmatch1d(_Matching):
    """IRAF's irmatch1d, from noao/nproto/ir/irmatch1d.x. Checked against IRAF 2.18."""

    name = "irmatch1d"
    description = "Align the frames of a mosaic and match their levels in the order taken."
    Params = IrmatchParams

    def _match_step(self, params) -> list[Step]:
        return [Step("match", params.match or "none", why=WHY["along"])]

    def _matched(self, *args):
        from ..core import iralign

        return iralign.match_along(*args)


@register
class Irmatch2d(_Matching):
    """IRAF's irmatch2d, from noao/nproto/ir/irmatch2d.x. Checked against IRAF 2.18."""

    name = "irmatch2d"
    description = "Align the frames of a mosaic and match their levels in both directions."
    Params = IrmatchParams

    def _match_step(self, params) -> list[Step]:
        return [Step("match", params.match or "none", why=WHY["both"])]

    def _matched(self, *args):
        from ..core import iralign

        return iralign.match_both(*args)
