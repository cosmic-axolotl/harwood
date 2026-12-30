"""IRAF's proto package, its small tasks: imcntr, epix, imscale and ringavg on pixels, fields,
joinlines and interp on text, hfix and mkglbhdr on headers.

From iraf-community 2.18, pkg/proto (core/protools.py names the files). See
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult, Template, format_field
from .imfilter import _pairs

WHY = {
    "center": "The columns of the box are added up, and the lines: the centre is where the "
              "sums over their mean balance. If it is more than a pixel off, the box moves "
              "there and it is done once more.",
    "around": "The median and the mean of the pixels about it, the far ones left out, say "
              "what the pixel should be.",
    "edit": "In place, in the image's own pixel type: an image of integers drops the "
            "fraction.",
    "mean": "Every pixel between --lower and --upper counts. With stars or bad pixels in the "
            "image, the limits keep the mean on the sky.",
    "scale": "One number multiplies the whole image, so ratios between pixels stay as they "
             "were. The variance goes with its square.",
    "rings": "A pixel belongs to the ring its centre is in. The error of the mean is the "
             "scatter over the square root of how many there are.",
    "fields": "Words are apart by blanks, and one in quotes is whole. Lines that begin with # "
              "are not data.",
    "join": "Line 1 of each file, then line 2 of each: the files have to be in the same "
            "order.",
    "interp": "spline goes through the points with two parabolas, one by the points on each "
              "side, blended; linear, straight from one to the next. Past the ends both only "
              "guess.",
    "header": "The header goes to a text file, the command changes it, and it comes back. The "
              "cards that say how the pixels are stored stay out: with them wrong, the image "
              "could not be read.",
    "common": "A card stays when every image has it exactly the same, its value and its "
              "comment. What is left describes the night, or the instrument, and not one "
              "exposure.",
}


def _text(name: str) -> str:
    if name == "STDIN":
        return sys.stdin.read()
    if not Path(name).is_file():
        advice.fail(f"Cannot open file ({name})", "check the name, or give STDIN for a pipe",
                    FileNotFoundError)
    return Path(name).read_text(encoding="utf-8", errors="replace")


def _specs(names):
    from ..core import images

    specs = images.expand(names)
    if not specs:
        advice.fail(f"'{' '.join(names)}' matches no image",
                    "check the name, or run `harwood sections` on the template",
                    FileNotFoundError)
    for spec in specs:
        if not spec.path.exists():
            advice.fail(f"[{spec}] not found", "check the name of the image",
                        FileNotFoundError)
    return specs


def _plane(spec):
    from ..core import images

    data, _ = images.read(spec)
    if data.ndim != 2:
        advice.fail(f"{spec} has {data.ndim} axes, and this is done in two",
                    "give a plane of a cube as a section, 'cube.fits[*,*,1]'")
    return data


# -------------------------------------------------------------- imcntr

class ImcntrParams(TaskParams):
    input: list[str] = Field(..., description="Images with the star at about the same place.",
                             json_schema_extra={"positional": True})
    x_init: float = Field(..., description="About where it is, in x.",
                          json_schema_extra={"positional": True})
    y_init: float = Field(..., description="About where it is, in y.",
                          json_schema_extra={"positional": True})
    cboxsize: int = Field(5, ge=3, description="Side of the box, some 2 FWHM; an even one is "
                                               "a pixel less.")


@register
class Imcntr(Task[ImcntrParams]):
    """IRAF's imcntr, from pkg/proto/t_imcntr.x."""

    name = "imcntr"
    package = "proto"
    description = "The centre of a star near a given place, in one image or many."
    Params = ImcntrParams

    def plan(self, params: ImcntrParams) -> list[Step]:
        return [Step("center", f"near {params.x_init:g}, {params.y_init:g}, box of "
                               f"{params.cboxsize}", why=WHY["center"])]

    def execute(self, params: ImcntrParams) -> TaskResult:
        from ..core import protools

        rows, lines = [], []
        for spec in _specs(params.input):
            found = protools.center(_plane(spec), params.x_init, params.y_init,
                                    params.cboxsize)
            if found is None:
                advice.fail(f"{params.x_init:g}, {params.y_init:g} is outside {spec}",
                            "give a place inside the image")
            rows.append({"image": str(spec), "x": found[0], "y": found[1]})
            lines.append(f"[{spec}] x: {found[0]:8.3f}   y: {found[1]:8.3f}")
        return TaskResult(data={"rows": rows}, stdout=lines, steps=self.plan(params))


# ---------------------------------------------------------------- epix

class EpixParams(TaskParams):
    image: str = Field(..., description="The image to edit.",
                       json_schema_extra={"positional": True})
    xcoord: int = Field(..., description="The pixel's column.",
                        json_schema_extra={"positional": True})
    ycoord: int = Field(..., description="The pixel's line.",
                        json_schema_extra={"positional": True})
    new_value: float | None = Field(None, description="Its new value. With none, the pixels "
                                                      "about it are only shown.",
                                    json_schema_extra={"positional": True})
    boxsize: int = Field(3, ge=1, description="Side of the box of pixels shown.")
    ksigma: float = Field(2.5, ge=0, description="The mean leaves out what is farther than "
                                                 "this many sigma; 0 is Chauvenet's "
                                                 "criterion.")
    edit_image: bool = Field(True, description="Write the new value.")
    verbose: bool = Field(True, description="Show the pixels about it, their median and mean.")


def _stored(value: float, header, dtype):
    """The number the file holds for a value: truncated in an image of integers, as IRAF
    does."""
    import numpy as np

    raw = (value - header.get("BZERO", 0.0)) / header.get("BSCALE", 1.0)
    if dtype.kind == "f":
        return raw
    limits = np.iinfo(dtype)
    if not limits.min <= int(raw) <= limits.max:
        advice.fail(f"{value:g} does not fit in this image's pixels, integers of "
                    f"{dtype.itemsize * 8} bits",
                    "give a smaller value, or make the image real first with harwood "
                    "chpixtype")
    return int(raw)


@register
class Epix(Task[EpixParams]):
    """IRAF's epix, from pkg/proto/epix.x."""

    name = "epix"
    package = "proto"
    description = "Show the pixels about one, and give it a new value."
    Params = EpixParams

    def plan(self, params: EpixParams) -> list[Step]:
        at = f"[{params.xcoord},{params.ycoord}]"
        steps = [Step("look", f"{at}, box of {params.boxsize}", why=WHY["around"])] \
            if params.verbose else []
        if params.edit_image and params.new_value is not None:
            steps.append(Step("edit", f"{params.image}{at} = {params.new_value:g}",
                              why=WHY["edit"]))
        return steps

    def execute(self, params: EpixParams) -> TaskResult:
        from astropy.io import fits

        from ..core import images, iraffmt, protools

        spec = _specs([params.image])[0]
        data = _plane(spec)
        x, y = params.xcoord, params.ycoord
        if not (1 <= x <= data.shape[1] and 1 <= y <= data.shape[0]):
            advice.fail(f"[{x},{y}] is outside {spec}, {data.shape[1]} x {data.shape[0]}",
                        "columns and lines are counted from 1")
        cut, (x1, y1), (median, mean, sigma, n) = protools.around(data, x, y, params.boxsize,
                                                                  params.ksigma)
        lines, found = [], {"old": float(data[y - 1, x - 1]), "median": median, "mean": mean,
                            "sigma": sigma, "sample": n}
        if params.verbose:
            lines.append(" " * 7 + "".join(f"{x1 + i:8d} " for i in range(cut.shape[1])))
            for j, row in enumerate(cut):
                shown = "".join(iraffmt.printf(float(v), "g", 6, width=8).rjust(8) + " "
                                for v in row)
                lines.append(f"{y1 + j:8d} {shown}")
            shown = ["INDEF" if v is None else iraffmt.g(float(v))
                     for v in (median, mean, sigma)]
            lines.append(f"median {shown[0]}, mean {shown[1]}, sigma {shown[2]}, sample {n} "
                         "pixels")
        written = []
        if params.edit_image and params.new_value is not None:
            if spec.section:
                advice.fail("the pixel is edited in the image, not in a section of it",
                            "give the image's name alone, and its own column and line")
            hdul, hdu = images.open_hdu(spec)
            index = hdul.index(hdu)
            hdul.close()
            with fits.open(spec.path, mode="update", memmap=False,
                           do_not_scale_image_data=True) as hdul:
                hdu = hdul[index]
                value = _stored(params.new_value, hdu.header, hdu.data.dtype)
                old = iraffmt.g(float(data[y - 1, x - 1]))
                hdu.data[y - 1, x - 1] = value
                hdul[_header_at(spec)].header.add_history(
                    f"harwood epix: [{x},{y}] was {old}, now {params.new_value:g}")
            written.append(Path(spec.path))
            found["new"] = params.new_value
        return TaskResult(data=found, stdout=lines or None, outputs=written,
                          steps=self.plan(params))


# ------------------------------------------------------------- imscale

class ImscaleParams(TaskParams):
    input: list[str] = Field(..., description="Images to scale.",
                             json_schema_extra={"positional": True})
    output: str = Field(..., description="One output for each, a directory or a template.",
                        json_schema_extra={"positional": True})
    mean: float = Field(1.0, description="The mean the output has.")
    lower: float | None = Field(None, description="The mean leaves out pixels below this.")
    upper: float | None = Field(None, description="The mean leaves out pixels above this.")
    verbose: bool = Field(False, description="Print the means and the scale.")
    format: Template = format_field()


def _mean(data, lower, upper, single: bool = False):
    """The mean between two limits, or None. IRAF adds in single precision, and the sum of a
    large image stops growing as it should; `single` does it so."""
    import numpy as np

    values = data.astype(np.float32).ravel()
    kept = np.ones(values.size, bool)
    if lower is not None:
        kept &= values >= np.float32(lower)
    if upper is not None:
        kept &= values <= np.float32(upper)
    if not kept.any():
        return None
    if single:
        return np.float32(np.add.accumulate(values[kept], dtype=np.float32)[-1]
                          / np.float32(kept.sum()))
    return np.float32(values[kept].mean(dtype=np.float64))


@register
class Imscale(Task[ImscaleParams]):
    """IRAF's imscale, from pkg/proto/t_imscale.x."""

    name = "imscale"
    package = "proto"
    description = "Scale images to a given mean."
    Params = ImscaleParams

    def plan(self, params: ImscaleParams) -> list[Step]:
        limits = "all the pixels" if params.lower is None and params.upper is None else \
            f"pixels from {params.lower or 'the lowest'} to {params.upper or 'the highest'}"
        return [Step("mean", limits, why=WHY["mean"]),
                Step("scale", f"to a mean of {params.mean:g}", why=WHY["scale"]),
                Step("write", params.output)]

    def execute(self, params: ImscaleParams) -> TaskResult:
        import numpy as np

        from ..core import iraffmt, mef

        rows, lines, written, warnings = [], [], [], []
        huge = np.float32(0.99e37)
        for spec, destination in _pairs(params.input, params.output, "%flat%flatn%"):
            data, header, var, quality = mef.load(spec)
            before = _mean(data, params.lower, params.upper)
            if before is None:
                advice.fail(f"{spec} has no pixels between the limits",
                            "see its range with harwood imstatistics, and change --lower or "
                            "--upper")
            if before == 0:
                advice.fail(f"the mean of {spec} is 0, and no scale changes it",
                            "leave pixels out with --lower or --upper")
            scale = np.float32(np.float32(params.mean) / before)
            files, notes = mef.save(destination, data.astype(np.float32) * scale, header,
                                    None if var is None else var * float(scale) ** 2, quality,
                                    format=params.format)
            written.extend(files)
            warnings.extend(n for n in notes if n not in warnings)
            rows.append({"image": str(spec), "mean": float(before), "scale": float(scale),
                         "output": str(destination)})
            low = -huge if params.lower is None else params.lower
            high = huge if params.upper is None else params.upper
            g = [iraffmt.g(float(np.float32(v)))
                 for v in (low, high, before, scale, params.mean)]
            lines += ["Task imscale:", f"    Lower = {g[0]}", f"    Upper = {g[1]}",
                      f"    {spec}:  Mean = {g[2]}", f"    Scale = {g[3]}",
                      f"    {destination}:  Mean = {g[4]}"]
        return TaskResult(data={"rows": rows}, stdout=lines if params.verbose else None,
                          outputs=written, warnings=warnings, steps=self.plan(params))


# ------------------------------------------------------------- ringavg

class RingavgParams(TaskParams):
    image: str = Field(..., description="The image.", json_schema_extra={"positional": True})
    xc: float = Field(..., description="Centre of the rings, x.",
                      json_schema_extra={"positional": True})
    yc: float = Field(..., description="Centre of the rings, y.",
                      json_schema_extra={"positional": True})
    r1: float = Field(0.0, ge=0, description="Inner radius of the first ring.")
    r2: float = Field(10.0, gt=0, description="Outer radius of the last.")
    dr: float = Field(1.0, gt=0, description="Width of each ring.")
    labels: bool = Field(True, description="Print the names of the columns.")
    vebars: bool = Field(False, description="Print the deviations negative, as graph takes "
                                            "them for error bars.")


@register
class Ringavg(Task[RingavgParams]):
    """IRAF's ringavg, from pkg/proto/ringavg.cl."""

    name = "ringavg"
    package = "proto"
    description = "The mean of the pixels in rings about a centre."
    Params = RingavgParams

    def plan(self, params: RingavgParams) -> list[Step]:
        return [Step("rings", f"about {params.xc:g}, {params.yc:g}, from {params.r1:g} to "
                              f"{params.r2:g} in steps of {params.dr:g}", why=WHY["rings"])]

    def execute(self, params: RingavgParams) -> TaskResult:
        from ..core import protools

        spec = _specs([params.image])[0]
        found = protools.rings(_plane(spec), params.xc, params.yc, params.r1, params.r2,
                               params.dr)
        if not found:
            advice.fail(f"no pixels of {spec} are within {params.r2:g} of {params.xc:g}, "
                        f"{params.yc:g}", "give a centre in the image, or a larger --r2")
        names = ("rmin", "rmax", "npix", "average", "stddev", "stderr")
        lines = ["# {:>6} {:>8} {:>8} {:>10} {:>10} {:>10}".format(
            "R min", "R max", "Npix", "Average", "Std Dev",
            "Std Err")] if params.labels else []
        sign = -1 if params.vebars else 1
        for low, high, n, mean, scatter, error in found:
            shown = " ".join(f"{v:10.4g}" for v in (mean, sign * scatter, sign * error))
            lines.append(f"{low:8.2f} {high:8.2f} {n:8d} {shown}")
        return TaskResult(data={"rows": [dict(zip(names, r, strict=True)) for r in found]},
                          stdout=lines, steps=self.plan(params))


# -------------------------------------------------------------- fields

class FieldsParams(TaskParams):
    files: list[str] = Field(..., description="Text files, or STDIN.",
                             json_schema_extra={"positional": True})
    fields: str = Field(..., description="The columns to print, in the order wanted: 1,3 or "
                                         "4-2.",
                        json_schema_extra={"positional": True})
    lines: str = Field("1-", description="The lines to take them from, as 1-10,15.")
    quit_if_missing: bool = Field(False, description="Stop at a line without all the columns.")
    print_file_names: bool = Field(False, description="Begin each line with the file's name.")


def _columns(text: str) -> list[int]:
    """fi_decode_ranges and fi_xpand: the columns asked for, as asked."""
    from .proto import _decode_ranges

    try:
        ranges = _decode_ranges(text, 1)
    except ValueError:
        advice.fail(f"Error in field specification: '{text}'", "write it as 1,3 or 2-5")
    out = []
    for first, last, step in ranges:
        last = min(last, 100)
        out += range(first, last + 1, step) if first <= last else range(first, last - 1, -step)
    return out


@register
class Fields(Task[FieldsParams]):
    """IRAF's fields, from pkg/proto/fields.x."""

    name = "fields"
    package = "proto"
    description = "Columns of a text file."
    Params = FieldsParams

    def plan(self, params: FieldsParams) -> list[Step]:
        return [Step("fields", f"{params.fields} of lines {params.lines}", why=WHY["fields"])]

    def execute(self, params: FieldsParams) -> TaskResult:
        from ..core import images, protools
        from .proto import _decode_ranges, _in_ranges

        wanted = _columns(params.fields)
        try:
            ranges = _decode_ranges(params.lines, 1)
        except ValueError:
            advice.fail(f"Error in line specification: '{params.lines}'", "write it as "
                         "1-10,15")
        lines, rows, short = [], [], 0
        for name in [n for item in params.files for n in images.split_list(item)]:
            for number, line in protools.records(_text(name)):
                if not _in_ranges(ranges, number):
                    continue
                words = protools.words(line)
                row = []
                for k in wanted:
                    if not 1 <= k <= len(words):
                        if params.quit_if_missing:
                            advice.fail(f"Missing field in input. FILE: {name}, line {number}",
                                        "leave --quit-if-missing out to print what there is")
                        short += bool(words)
                        break
                    row.append(words[k - 1])
                rows.append(row)
                lines.append("".join(f"{w}   " for w in ([name] if params.print_file_names
                                                         else []) + row))
        warnings = [advice.note(f"{short} lines had fewer columns than asked for",
                                "the output has what they had")] if short else []
        return TaskResult(data={"rows": rows}, stdout=lines, warnings=warnings,
                          steps=self.plan(params))


# ----------------------------------------------------------- joinlines

class JoinlinesParams(TaskParams):
    input: list[str] = Field(..., description="Text files to put side by side, or STDIN.",
                             json_schema_extra={"positional": True})
    output: str = Field("STDOUT", description="A file to add the lines to.")
    delim: str = Field(" ", description="What goes between the lines of two files.")
    missing: str = Field("Missing", description="What stands for a line a file does not have.")
    maxchars: int | None = Field(None, ge=2, description="Cut the lines at this many "
                                                         "characters, their end included. "
                                                         "IRAF cuts at 161.")
    shortest: bool = Field(True, description="Stop at the end of the shortest file.")
    verbose: bool = Field(True, description="Tell of lines cut and files not finished.")


@register
class Joinlines(Task[JoinlinesParams]):
    """IRAF's joinlines, from pkg/proto/t_joinlines.x."""

    name = "joinlines"
    package = "proto"
    description = "Text files side by side, line by line."
    Params = JoinlinesParams

    def plan(self, params: JoinlinesParams) -> list[Step]:
        return [Step("join", ", ".join(params.input), why=WHY["join"]),
                Step("write", params.output)]

    def execute(self, params: JoinlinesParams) -> TaskResult:
        from ..core import images

        names = [n for item in params.input for n in images.split_list(item)]
        files = [_text(n).splitlines() for n in names]
        count = (min if params.shortest else max)(len(f) for f in files)
        lines, cut = [], 0
        for k in range(count):
            line = params.delim.join(f[k] if k < len(f) else params.missing for f in files)
            if params.maxchars is not None and len(line) > params.maxchars - 1:
                line = line[:params.maxchars - 1]
                cut += 1
            lines.append(line)
        warnings, written = [], []
        done = sum(len(f) <= count for f in files)
        if cut and params.verbose:
            warnings.append(advice.warn(f"{cut} lines truncated at {params.maxchars} "
                                         "characters",
                                        "raise --maxchars, or leave it out"))
        if done < len(files) and params.verbose:
            warnings.append(advice.warn(f"{done}/{len(files)} files completed",
                                        "the others have more lines: --no-shortest goes on to "
                                        "the end of the longest"))
        if params.output != "STDOUT":
            with open(params.output, "a", encoding="utf-8", newline="\n") as file:
                file.writelines(f"{line}\n" for line in lines)
            written.append(Path(params.output))
        return TaskResult(data={"lines": count, "cut": cut}, outputs=written,
                          warnings=warnings, stdout=None if written else lines,
                          steps=self.plan(params))


# -------------------------------------------------------------- interp

class InterpParams(TaskParams):
    tbl_file: str = Field(..., description="The table: x and y on each line, x going one way.",
                          json_schema_extra={"positional": True})
    input: list[str] = Field(["STDIN"], description="Files with the x's to find y at, one a "
                                                    "line.")
    int_mode: Literal["spline", "linear"] = Field("spline", description="A curve through the "
                                                                        "points, or straight "
                                                                        "lines.")
    curve_gen: bool = Field(False, description="From --x1 to --x2 in steps of --dx instead; "
                                               "giving them says so.")
    x1: float | None = Field(None, description="The first x of the curve.")
    x2: float | None = Field(None, description="The last.")
    dx: float | None = Field(None, description="The step between them.")


def _pairs_of(text: str, name: str, warnings: list) -> tuple[list, list]:
    from .astutil import scan_doubles

    xs, ys = [], []
    for number, line in enumerate(text.splitlines(), 1):
        values = scan_doubles(line)
        if len(values) >= 2:
            xs.append(values[0])
            ys.append(values[1])
        elif line.strip() and not line.lstrip().startswith("#"):
            warnings.append(advice.warn(f"Error reading x,y pairs: {name}, line {number}",
                                        "the line was left out: write two numbers in it"))
    if not xs:
        advice.fail("Table has no entries.", "the table is lines of x and y")
    ups = [b - a for a, b in zip(xs, xs[1:], strict=False)]
    if ups and not (all(u > 0 for u in ups) or all(u < 0 for u in ups)):
        advice.fail(f"the x's of {name} do not go one way",
                    "put its lines in order of x, each x once")
    return xs, ys


@register
class Interp(Task[InterpParams]):
    """IRAF's interp, from pkg/proto/interp.x and intrp.f."""

    name = "interp"
    package = "proto"
    description = "Values between the points of a table."
    Params = InterpParams

    def _curve(self, params) -> bool:
        given = [v is not None for v in (params.x1, params.x2, params.dx)]
        if not (params.curve_gen or any(given)):
            return False
        if not all(given):
            advice.fail("a curve needs --x1, --x2 and --dx", "give the three")
        if params.dx == 0 or params.dx * (params.x2 - params.x1) < 0:
            advice.fail("Interval paramater dx implies infinite loop.",
                        "give --dx the sign that goes from --x1 to --x2")
        return True

    def plan(self, params: InterpParams) -> list[Step]:
        where = f"from {params.x1:g} to {params.x2:g} in steps of {params.dx:g}" \
            if self._curve(params) else f"at the x's of {', '.join(params.input)}"
        return [Step("interpolate", f"{params.tbl_file}, {params.int_mode}, {where}",
                     why=WHY["interp"])]

    def execute(self, params: InterpParams) -> TaskResult:
        import math

        from ..core import images, iraffmt, protools
        from .astutil import scan_doubles

        warnings: list = []
        xtab, ytab = _pairs_of(_text(params.tbl_file), params.tbl_file, warnings)
        if self._curve(params):
            steps = math.floor((params.x2 - params.x1) / params.dx + 1e-6)
            at = [params.x1 + k * params.dx for k in range(steps + 1)]
        else:
            at = []
            for name in [n for item in params.input for n in images.split_list(item)]:
                for number, line in enumerate(_text(name).splitlines(), 1):
                    values = scan_doubles(line)
                    if values:
                        at.append(values[0])
                    elif line.strip() and not line.lstrip().startswith("#"):
                        warnings.append(advice.warn(f"{name}, line {number} is not a number: "
                                                    f"{line.strip()}", "the line was left "
                                                     "out"))
        low, high = min(xtab), max(xtab)
        found = [protools.interpolate(xtab, ytab, x, params.int_mode == "linear") for x in at]
        past = sum(not low <= x <= high for x in at)
        if past and len(xtab) > 1:
            warnings.append(advice.warn(f"{past} of the {len(at)} x's are past the ends of "
                                        f"the table, {low:g} to {high:g}",
                                        "their y's are extrapolated, and only as good as "
                                        "that"))

        def shown(v):
            return iraffmt.printf(float(v), "g", 5, width=12).rjust(12)

        return TaskResult(data={"rows": [{"x": x, "y": y} for x, y in zip(at, found,
                                                                         strict=True)]},
                          stdout=[f"{shown(x)}  {shown(y)}" for x, y in zip(at, found,
                                                                          strict=True)],
                          warnings=warnings, steps=self.plan(params))


# --------------------------------------------------------------- headers

#: What says how the pixels are stored, and is not the person's to change.
_STORED = ("SIMPLE", "XTENSION", "BITPIX", "NAXIS", "EXTEND", "PCOUNT", "GCOUNT", "GROUPS",
           "TFIELDS", "BSCALE", "BZERO", "BLANK", "EXTNAME", "EXTVER", "INHERIT", "CHECKSUM",
           "DATASUM", "END")


def _is_stored(keyword: str) -> bool:
    import re

    return keyword in _STORED or bool(re.fullmatch(r"NAXIS\d+|Z(IMAGE|CMPTYPE|BITPIX|NAXIS\d*|"
                                                   r"TILE\d+|NAME\d+|VAL\d+)", keyword))


def _cards(header) -> list[str]:
    """The header as lines of 80, without what says how the pixels are stored."""
    out = []
    for card in header.cards:
        if not _is_stored(card.keyword):
            image = card.image
            out += [image[k:k + 80].rstrip() for k in range(0, max(len(image), 1), 80)]
    return out


def _header_at(spec) -> int:
    """The header of the exposure is the file's first, as hedit takes it, and the pixels may be
    in another; an extension given by name or number is that one."""
    from ..core import images

    if spec.extension is None:
        return 0
    hdul, hdu = images.open_hdu(spec)
    index = hdul.index(hdu)
    hdul.close()
    return index


class HfixParams(TaskParams):
    images: list[str] = Field(..., description="Images whose headers are to be fixed.",
                              json_schema_extra={"positional": True})
    command: str = Field("", description="A command of the system's to run on the header, a "
                                         "text file it calls $fname; $image is the image. "
                                         "Empty: open it in an editor.")
    update: bool = Field(True, description="Put the changed text back in the image.")


def _legal(line: str) -> str | None:
    """t_hfix: a card's 80 characters, or None for a line that is not one."""
    import re

    line = line.strip(" \t").rstrip("\r\n") if line.strip() else ""
    keyword = re.match(r"[0-9A-Z_-]*", line)[0]
    rest = line[len(keyword):]
    blanks = len(rest) - len(rest.lstrip(" "))
    at = len(keyword) + min(blanks, max(8 - len(keyword), 0))
    if at < 8 and at < len(line):
        return None
    if line[at:at + 1] == "=" and line[at + 1:at + 2] != " ":
        return None
    return line[:80].ljust(80)


@register
class Hfix(Task[HfixParams]):
    """IRAF's hfix, from pkg/proto/t_hfix.x."""

    name = "hfix"
    package = "proto"
    description = "Fix headers as text, with an editor or a command."
    Params = HfixParams

    def plan(self, params: HfixParams) -> list[Step]:
        steps = [Step("edit", params.command or "in an editor", why=WHY["header"])]
        if params.update:
            steps.append(Step("write", ", ".join(params.images)))
        return steps

    def _change(self, params, spec, file: Path) -> None:
        import shlex
        import subprocess

        from ..core import editor

        command = params.command.strip().removeprefix("!").strip()
        if command in ("", "edit $fname"):
            if not editor.edit(file):
                advice.fail("there is no terminal or window to open an editor in",
                            "give a --command that changes $fname")
            return
        def quote(text):
            return f'"{text}"' if sys.platform == "win32" else shlex.quote(str(text))

        command = command.replace("$image", quote(spec.path)).replace("$fname", quote(file))
        done = subprocess.run(command, shell=True, capture_output=True, text=True, check=False)
        if done.stdout.strip():
            self._said += done.stdout.splitlines()
        if done.returncode:
            advice.fail(f"the command stopped with status {done.returncode}: "
                        f"{done.stderr.strip()[:200]}",
                        f"{spec.path} was left as it was; try the command on a text file")

    def execute(self, params: HfixParams) -> TaskResult:
        import tempfile

        from astropy.io import fits


        self._said: list[str] = []
        rows, written, warnings = [], [], []
        for spec in _specs(params.images):
            index = _header_at(spec)
            with fits.open(spec.path, memmap=False) as hdul:
                before = _cards(hdul[index].header)
            with tempfile.TemporaryDirectory(prefix="hfix") as folder:
                file = Path(folder) / "header.txt"
                file.write_text("\n".join(before) + "\n", encoding="latin-1", newline="\n")
                self._change(params, spec, file)
                if not file.exists():
                    advice.fail("the command took the header's file away",
                                "it has to leave the changed text in $fname")
                after = file.read_text(encoding="latin-1").splitlines()
            cards = []
            for number, line in enumerate(after, 1):
                card = _legal(line)
                if card is None or _is_stored(card[:8].strip()):
                    warnings.append(advice.warn(
                        f"{spec.path}: line {number} is not a card of the header: "
                        f"{line.strip()[:60]}",
                        "it was left out. The keyword is up to 8 capitals, and the = is in "
                        "column 9 with a blank after it" if card is None else
                        "it was left out: it says how the pixels are stored"))
                    continue
                cards.append(card)
            changed = [c.rstrip() for c in cards] != before
            rows.append({"image": str(spec), "cards": len(cards),
                         "changed": changed and params.update})
            if not (params.update and changed):
                continue
            new = fits.Header.fromstring("".join(cards))
            with fits.open(spec.path, mode="update", memmap=False,
                           do_not_scale_image_data=True) as hdul:
                header = hdul[index].header
                for at in range(len(header) - 1, -1, -1):
                    if not _is_stored(header.cards[at].keyword):
                        del header[at]
                for card in new.cards:
                    header.append(card, end=True, bottom=True)
            written.append(Path(spec.path))
        return TaskResult(data={"rows": rows}, stdout=self._said or None, outputs=written,
                          warnings=warnings, steps=self.plan(params))


class MkglbhdrParams(TaskParams):
    input: list[str] = Field(..., description="Images to compare.",
                             json_schema_extra={"positional": True})
    output: str = Field(..., description="The image to make: a header, and no pixels.",
                        json_schema_extra={"positional": True})
    reference: str = Field("", description="The image whose cards, and their order, are "
                                           "taken. Empty: the first of the input.")
    exclude: str = Field("", description="Keywords to leave out, with commas.")


@register
class Mkglbhdr(Task[MkglbhdrParams]):
    """IRAF's mkglbhdr, from pkg/proto/t_mkglbhdr.x."""

    name = "mkglbhdr"
    package = "proto"
    description = "The header cards that a list of images have in common."
    Params = MkglbhdrParams

    def plan(self, params: MkglbhdrParams) -> list[Step]:
        return [Step("compare", ", ".join(params.input), why=WHY["common"]),
                Step("write", params.output)]

    def execute(self, params: MkglbhdrParams) -> TaskResult:
        from astropy.io import fits

        from ..core import images

        specs = _specs(params.input)
        first = _specs([params.reference])[0] if params.reference.strip() else specs[0]
        left_out = {k.strip().upper()[:8] for k in images.split_list(params.exclude)} \
            if params.exclude.strip() else set()
        kept = [c for c in _cards(images.read_header(first)) if c[:8].strip() not in left_out
                or not c.strip()]
        total = sum(bool(c.strip()) for c in kept)
        for spec in specs:
            has = set(_cards(images.read_header(spec)))
            kept = [c for c in kept if not c.strip() or c in has]
        # A blank card only between two that are not, and only one.
        cards: list[str] = []
        for card in kept:
            if card.strip() or (cards and cards[-1].strip()):
                cards.append(card)
        while cards and not cards[-1].strip():
            cards.pop()
        name = Path(params.output)
        target = name if images.is_fits_name(name) else name.with_name(name.name + ".fits")
        if target.exists():
            advice.fail(f"{target} exists", "delete it, or give another name", FileExistsError)
        header = fits.Header.fromstring("".join(c.ljust(80) for c in cards))
        hdu = fits.PrimaryHDU()
        hdu.header["BITPIX"] = 16
        for card in header.cards:
            hdu.header.append(card, end=True, bottom=True)
        hdu.writeto(target)
        common = sum(bool(c.strip()) for c in cards)
        warnings = [] if common else [advice.warn("the images have no card in common",
                                                  "the output's header is empty")]
        return TaskResult(data={"cards": common, "compared": total}, outputs=[target],
                          warnings=warnings, steps=self.plan(params))
