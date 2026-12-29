"""imfit -- IRAF's images.imfit (fit1d, lineclean, imsurfit), and imred.generic's
background and flat1d, which are a fit1d of type difference and of type ratio.

`background` is what the long-slit course runs after transform: each line of the
rectified frame fitted across the slit on the sky's columns only (--sample), and
the fit subtracted -- the sky's lines gone, the galaxy left. The arithmetic is
core/fit1d.py, a port of IRAF's.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult

WHY = {
    "fit": "Each line (axis 1) or column (axis 2) fitted with ICFIT on the sample "
           "points -- for a sky, the columns off the object -- with rejection of what "
           "stands out.",
    "output": "The fit itself, the data minus it (a background subtracted), or the data "
              "over it (a normalization).",
    "write": "In real, a new image the size of the whole input -- zeros outside a "
             "section (ones for a ratio). An image that already exists is written in "
             "place only when a section says where, as IRAF writes it; without one it "
             "is made anew, so that no header of an earlier run is left in it.",
    "flat": "The lamp's own shape is not the detector's. The fit follows the lamp along the "
            "line, and what is left over it is how much each pixel answers.",
    "low": "Where the fit is below --minflat there is too little light to say anything: the "
           "flat is 1, which changes nothing.",
    "clean": "Each line fitted with ICFIT; what stands out by more than the limits is "
             "rejected, and the line fitted again without it.",
    "replace": "Only the rejected points change: they take the fit's value. Every other "
               "pixel is the input's.",
    "regions": "The surface should follow the background or the illumination, not what is "
               "on it: the regions leave the object out, and so does a median box larger "
               "than a star.",
    "surface": "Each line is fitted in x, and those coefficients in y. Cross terms let the "
               "slope along x change with y.",
    "surface reject": "Pixels further from the surface than the limits, in sigmas of the "
                      "residuals, are left out with those within --ngrow of them, and the "
                      "surface is fitted again.",
    "surface output": "The surface; the image less it; the image over it (1 where the "
                      "surface is below --div-min); or the image with the rejected pixels "
                      "replaced by the surface.",
}

FUNCTIONS = Literal["spline3", "legendre", "chebyshev", "spline1"]


class _LineFields(TaskParams):
    input: list[str] = Field(..., description="Images to fit. A section is fitted and "
                                              "written as a section.",
                             json_schema_extra={"positional": True})
    output: list[str] = Field(..., description="Output images, one each; the input "
                                               "itself to replace it.",
                              json_schema_extra={"positional": True})
    interactive: bool = Field(False, description="Set the fit by hand (IRAF's "
                                                 "interactive=yes): the lines asked for "
                                                 "are fitted in the icfit window, and "
                                                 "what is set there fits the image.")
    lines: list[str] = Field(default_factory=list, description="With --interactive, the "
                             "answers to 'Fit line =': 'N' or 'N M' (the average of lines "
                             "N to M), one each. Left out, they are asked in the "
                             "terminal; an empty answer ends.")
    cursor: str = Field("", description="The fits' keys from a file, 'x y 1 key' or "
                                        "':command' a line, each fit up to its q -- "
                                        "IRAF's graphics cursor file.")
    sample: str = Field("*", description="Points to fit, as ranges: '10:50 60:110'.")
    naverage: int = Field(1, description="Points averaged (positive) or medianed "
                                         "(negative) into each one fitted.")
    order: int = Field(1, ge=1, description="Order: polynomial terms, or spline pieces.")
    low_reject: float = Field(0.0, ge=0.0, description="Low rejection, in sigmas. 0: none.")
    high_reject: float = Field(0.0, ge=0.0, description="High rejection, in sigmas. "
                                                        "0: none.")
    niterate: int = Field(1, ge=0, description="Rejection iterations.")
    grow: float = Field(0.0, ge=0.0, description="Rejection growing radius, in pixels.")


class _FitFields(_LineFields):
    axis: Literal[1, 2] = Field(1, description="1: fit along the lines (across the "
                                               "columns); 2: along the columns.")


class Fit1dParams(_FitFields):
    type: Literal["fit", "difference", "ratio"] = Field(
        ..., description="What is written: the fit, data - fit, or data / fit.",
        json_schema_extra={"positional": True})
    bpm: str = Field("", description="Bad pixel masks (nonzero: left out of the fit), "
                                     "one or one each.")
    function: FUNCTIONS = Field("spline3", description="The fitting function.")


class BackgroundParams(_FitFields):
    function: FUNCTIONS = Field("chebyshev", description="The fitting function.")


class Flat1dParams(_FitFields):
    function: FUNCTIONS = Field("spline3", description="The fitting function.")
    low_reject: float = Field(2.5, ge=0.0, description="Low rejection, in sigmas. 0: none.")
    high_reject: float = Field(2.5, ge=0.0, description="High rejection, in sigmas. "
                                                        "0: none.")
    grow: float = Field(1.0, ge=0.0, description="Rejection growing radius, in pixels.")
    minflat: float = Field(0.0, description="Where the fit is below this, the flat is 1.")


class LinecleanParams(_LineFields):
    lines: list[str] = Field(default_factory=list, description="With --interactive, the "
                             "answers to 'Fit line =': 'N', or 'N M' for line N of band M, "
                             "one each. Left out, they are asked in the terminal; an empty "
                             "answer ends.")
    function: FUNCTIONS = Field("spline3", description="The fitting function.")
    low_reject: float = Field(2.5, ge=0.0, description="Low rejection, in sigmas. 0: none.")
    high_reject: float = Field(2.5, ge=0.0, description="High rejection, in sigmas. "
                                                        "0: none.")
    grow: float = Field(1.0, ge=0.0, description="Rejection growing radius, in pixels.")


class ImsurfitParams(TaskParams):
    input: list[str] = Field(..., description="Images to fit. Lists, globs and sections "
                                              "expand.",
                             json_schema_extra={"positional": True})
    output: list[str] = Field(..., description="Output images, one each.",
                              json_schema_extra={"positional": True})
    xorder: int = Field(..., ge=1, description="Order in x: polynomial terms (2 is a slope), "
                                               "or spline pieces.",
                        json_schema_extra={"positional": True})
    yorder: int = Field(..., ge=1, description="Order in y.",
                        json_schema_extra={"positional": True})
    type_output: Literal["fit", "residual", "response", "clean"] = Field(
        "fit", description="What is written: the surface; the image less it; the image over "
                           "it; or the image with the rejected pixels replaced by it.")
    function: Literal["legendre", "chebyshev", "spline3", "spline1"] = Field(
        "legendre", description="The surface.")
    cross_terms: bool = Field(True, description="Terms in both x and y, for the "
                                                "polynomials.")
    xmedian: int = Field(1, ge=1, description="Fit the medians of boxes this wide.")
    ymedian: int = Field(1, ge=1, description="Fit the medians of boxes this tall.")
    median_percent: float = Field(50.0, ge=0.0, le=100.0, description="A box counts with "
                                  "more than this percentage of its pixels in the regions.")
    lower: float = Field(0.0, ge=0.0, description="Reject below this many sigmas. 0: none.")
    upper: float = Field(0.0, ge=0.0, description="Reject above this many sigmas. 0: none.")
    ngrow: int = Field(0, ge=0, description="Radius around a rejected pixel left out too.")
    niter: int = Field(0, ge=0, description="Rejection iterations at most. 0: no rejection.")
    regions: Literal["all", "rows", "columns", "border", "sections", "circle",
                     "invcircle"] = Field(
        "all", description="The pixels fitted; each choice but all has its parameter below. "
                           "invcircle is outside the circle.")
    rows: str = Field("*", description="With --regions rows: '1-50,80-120'.")
    columns: str = Field("*", description="With --regions columns: '1-50,80-120'.")
    border: str = Field("50", description="With --regions border: its width, in pixels.")
    sections: str = Field("", description="With --regions sections: a file with 'x1 x2 y1 "
                                          "y2' a line.")
    circle: str = Field("", description="With --regions circle or invcircle: 'xcenter "
                                        "ycenter radius'.")
    div_min: float | None = Field(None, description="With --type-output response: 1 where "
                                                    "the surface is below this. Empty is "
                                                    "IRAF's INDEF: only where it is 0.")
    pixtype: Literal["", "short", "ushort", "int", "real", "double"] = Field(
        "", description="The output's pixel type. Empty: the input's, as IRAF; integers "
                        "are truncated.")


def _pairs(inputs, outputs):
    from ..core import images

    ins, given = [], []
    for group in inputs:
        for piece in images.split_list(group):
            found = images.expand(piece)
            if not found:
                advice.fail(f"{piece} matches no image", "check the name",
                            FileNotFoundError)
            ins += found
            given += [piece] if len(found) == 1 else [str(s) for s in found]
    outs = [p for g in outputs for p in images.split_list(g) if p.strip()]
    if len(ins) != len(outs):
        advice.fail("Input and output image lists do not match",
                    f"{len(ins)} inputs and {len(outs)} outputs: give one each")
    return ins, given, outs


def _output(name: str):
    """imgimage and imgsection of an output name: its file and its section."""
    from ..core import images

    spec = images.parse(name)
    path = Path(spec.path)
    if path.suffix not in (".fits", ".fit", ".fz"):
        path = path.with_name(f"{path.name}.fits")
    return path, spec.section or ""


def run_fit1d(params, kind: str, function: str, bpms: list[str], task: str):
    """t_fit1d: each input fitted and its output written as f1d_immap maps it."""
    import numpy as np

    from ..core import fit1d, images, imsum, mef, pixels, pixmask
    from .longslit import _forget

    _forget(params.cursor)
    ins, given, outs = _pairs(params.input, params.output)
    if len(bpms) > 1 and len(bpms) != len(ins):
        advice.fail("Input and mask lists do not match", "give one mask, or one each")
    spec = {k: getattr(params, k) for k in ("sample", "naverage", "order", "low_reject",
                                            "high_reject", "niterate", "grow")}
    spec["function"] = function
    answers = list(params.lines)
    written, warnings, rows, text = [], [], [], []
    bpm = ""
    for k, (inspec, name, output) in enumerate(zip(ins, given, outs, strict=True)):
        if k < len(bpms):
            bpm = bpms[k]
        hdul, hdu = images.open_hdu(images.ImageSpec(inspec.path, inspec.extension))
        try:
            stored = np.array(hdu.data)
            header = images.inherited(hdul, hdu)
        finally:
            hdul.close()
        if stored.ndim > 2 and kind != "clean":
            warnings.append(advice.warn(f"{name}: Image dimensions > 2 are not "
                                        "implemented", "fit a 1-D or 2-D image"))
            continue
        if getattr(params, "axis", 1) > stored.ndim:
            warnings.append(advice.warn(f"{name}: Axis exceeds image dimension",
                                        "use --axis 1 for a 1-D image"))
            continue
        cut = (pixels.parse_section(inspec.section.strip("[]"), stored.shape)
               if inspec.section else tuple(slice(None) for _ in stored.shape))
        data = imsum.convert(imsum.ieee_in(stored), np.float32)[cut]
        opath, osect = _output(output)
        # IRAF's f1d_immap opens an output that exists READ_WRITE and writes the fit
        # into it, header and all kept: the way to build an image section by
        # section. Without a section every pixel is written anyway, and all an old
        # output would keep is its header -- the world coordinates of the input it
        # was made from before (a background run again after a new transform kept
        # the old dispersion). So harwood writes into an existing output only when
        # a section says where, or when it is the input itself (fitted in place);
        # otherwise it makes the output anew from the input.
        if opath.exists() and (inspec.section or osect
                               or opath.resolve() == Path(inspec.path).resolve()):
            hd, h = images.open_hdu(images.ImageSpec(opath, None))
            try:
                target = np.array(h.data)
                theader = images.inherited(hd, h)
            finally:
                hd.close()
            ocut = (pixels.parse_section(osect.strip("[]"), target.shape) if osect
                    else cut)
            stale = _other_wcs(header, theader)
            if stale:
                warnings.append(advice.problem(
                    f"{output} already existed and the fit was written into its "
                    f"section, its header kept, as IRAF does; its world coordinates "
                    f"are not {name}'s ({stale})",
                    f"delete {output} and run again, unless you meant to write into "
                    f"it"))
        else:
            fill = 1.0 if kind in ("ratio", "flat") else 0.0
            # lineclean's output is a copy of the whole input, in its pixel type
            target = (np.array(stored) if kind == "clean"
                      else np.full(stored.shape, fill, np.float32))
            theader = header.copy()
            ocut = (pixels.parse_section(osect.strip("[]"), target.shape) if osect
                    else cut)
        if target[ocut].shape != data.shape:
            warnings.append(advice.warn(f"{name}: Input and output images have "
                                        "different sizes",
                                        "give an output section the size of the input's"))
            continue
        mask = None
        if bpm:
            full = pixmask.read(bpm, header, stored.shape)
            mask = None if full is None else np.asarray(full)[cut]
        if params.interactive and kind == "clean":
            spec = _by_hand_nd(params, data, name, header, spec, answers)
        elif params.interactive:
            spec = _by_hand(params, data, mask, name, header, spec, answers)
        data2 = data if data.ndim == 2 else data.reshape(-1, data.shape[-1])
        mask2 = None if mask is None else (mask if mask.ndim == 2 else mask[None, :])
        axis = getattr(params, "axis", 1) if data.ndim == 2 else 1
        values, messages = fit1d.fit1d(data2, axis, kind, spec, mask2,
                                       getattr(params, "minflat", 0.0))
        text += messages
        values = values.reshape(data.shape)
        out = np.array(target)
        out[ocut] = imsum.convert(values, out.dtype)
        if kind == "flat":
            theader["CCDMEAN"] = (1.0, "the flat's level")
            theader.remove("CCDMEANT", ignore_missing=True)
        theader["IRAF-TLM"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
        theader.add_history(f"{task}: {kind} of a {function} order {params.order} along "
                            f"axis {getattr(params, 'axis', 1)}")
        files, notes = mef.save(opath, out, theader, None, None, keep_type=True)
        warnings.extend(notes)
        written += files
        rows.append({"input": name, "output": output, "type": kind})
    return written, warnings, rows, text


def _other_wcs(source, target) -> str:
    """The world coordinate cards an existing output does not share with its
    input, as 'CRVAL2 6383.04 there, 6320.12 in the input'; empty when they agree
    (or the input has none). f1d_immap opens an existing output READ_WRITE, so a
    fit run again after the input changed keeps the output's old coordinates."""
    differ = []
    for prefix in ("CRVAL", "CD", "CDELT", "CRPIX", "LTV", "LTM"):
        for key in [k for k in source if k.startswith(prefix) and k[len(prefix):][:1]
                    .isdigit()]:
            if prefix == "CDELT" and any(d.startswith(f"CD{key[5:]}_") for d in differ):
                continue
            mine, theirs = source[key], target.get(key)
            try:
                same = theirs is not None and abs(float(mine) - float(theirs)) <= \
                    1e-6 * max(1.0, abs(float(mine)))
                if not same:
                    there = "none" if theirs is None else f"{float(theirs):.6g}"
                    differ.append(f"{key} {there} there, {float(mine):.6g} in the input")
            except (TypeError, ValueError):
                if str(mine) != str(theirs):
                    differ.append(f"{key} {theirs} there, {mine} in the input")
    return "; ".join(differ[:2])


def _answer(answers: list[str], prompt: str) -> str | None:
    """f1d_getline's getline: the next answer given; in the window, a question there
    (Cancel or an empty answer is the end, as Enter or Ctrl-D at the terminal); else
    the terminal's. None at the end (EOF, or nowhere to ask)."""
    import sys

    if answers:
        return answers.pop(0)
    qt = sys.modules.get("harwood.viewer._qt")
    if qt is not None and qt.window() is not None:
        from ..core.i18n import tr
        from ..viewer import ask

        hint = tr("a line, or two for their average (275, or 270 280); empty or Cancel "
                  "fits every line with what was set")
        text = ask.line(f"{prompt}\n\n({hint})", "harwood")
        return text if text and text.strip() else None
    if sys.stdin is None or not sys.stdin.isatty():
        return None
    try:
        return input(prompt + " ")
    except EOFError:
        return None


def _by_hand(params, data, mask, name: str, header, spec: dict, answers: list[str]):
    """f1d_fit1d's interactive part: for each line asked for, the average of the lines
    (xt_21imavg) fitted in the icfit window or from the cursor file; the parameters it
    leaves are those the image is fitted with."""
    import numpy as np

    from ..core import longslit
    from .longslit import _by_hand as icfit_by_hand

    title_line = str(header.get("OBJECT", "")).strip()
    if data.ndim == 1:
        x = np.arange(1, data.size + 1, dtype=np.float32)
        title = f"{name}\n{title_line}"
        spec, _ = icfit_by_hand(params, x, data.astype(np.float32), spec, title, "")
        return spec
    axis = params.axis
    nlines, ncols = data.shape
    imlen = nlines if axis == 1 else ncols
    what = "line" if axis == 1 else "column"
    while True:
        text = _answer(answers, f"{name}: Fit {what} =")
        if text is None:
            break
        words = text.replace(",", " ").split()
        numbers = []
        for word in words[:2]:
            try:
                numbers.append(int(word))
            except ValueError:
                break
        if not numbers:
            break
        i = max(1, min(imlen, numbers[0]))
        j = i if len(numbers) == 1 else max(1, min(imlen, numbers[1]))
        title = f"{name}: Fit {what} = {i} - {j}\n{title_line}"
        if axis == 1:
            x, y = longslit.aimavg(data, 1, 1, ncols, i, j)
        else:
            x, y = longslit.aimavg(data, 2, i, j, 1, nlines)
        spec, _ = icfit_by_hand(params, x, y, spec, title,
                                "Column" if axis == 1 else "Line")
    return spec


def _by_hand_nd(params, data, name: str, header, spec: dict, answers: list[str]):
    """lineclean's interactive part: lf_getline's lines, one by one and not averaged, of
    an image of any number of axes."""
    import numpy as np

    from .longslit import _by_hand as icfit_by_hand

    x = np.arange(1, data.shape[-1] + 1, dtype=np.float32)
    while True:
        prompt = f"{name}: Fit line ="
        text = _answer(answers, prompt)
        words = (text or "").replace(",", " ").split()
        at = []
        for word, size in zip(words, data.shape[-2::-1] or (1,), strict=False):
            try:
                at.append(max(1, min(size, int(word))))
            except ValueError:
                break
        if not at:
            return spec
        title = " ".join([prompt, *map(str, at)])
        at += [1] * (data.ndim - 1 - len(at))
        y = data[tuple(i - 1 for i in reversed(at[:data.ndim - 1]))]
        spec, _ = icfit_by_hand(params, x, y.astype(np.float32), spec,
                                f"{title}\n{str(header.get('OBJECT', '')).strip()}",
                                "Column")


@register
class Fit1d(Task[Fit1dParams]):
    """IRAF's fit1d, from images/imfit/src/fit1d.x: every line or column fitted with
    ICFIT, and the fit, the difference or the ratio written. Checked pixel for pixel
    against IRAF 2.18."""

    name = "fit1d"
    package = "imfit"
    description = "Fit a function to each line or column of images."
    Params = Fit1dParams

    def plan(self, params: Fit1dParams) -> list[Step]:
        return [Step("fit", f"{params.function} order {params.order} along axis "
                            f"{params.axis}, sample {params.sample}", why=WHY["fit"]),
                Step("output", params.type, why=WHY["output"]),
                Step("write", ", ".join(params.output), why=WHY["write"])]

    def execute(self, params: Fit1dParams) -> TaskResult:
        from ..core import images

        bpms = images.split_list(params.bpm) if params.bpm.strip() else []
        written, warnings, rows, text = run_fit1d(params, params.type, params.function,
                                                  bpms, "fit1d")
        data: dict = {"rows": rows}
        if text:
            data["text"] = text
        return TaskResult(outputs=written, steps=self.plan(params), data=data,
                          warnings=warnings, history=[f"fit1d: {len(rows)} image(s)"])


@register
class Flat1d(Task[Flat1dParams]):
    """IRAF's flat1d, from noao/imred/generic/flat1d.x: fit1d's ratio, with a floor for the
    fit. Checked pixel for pixel against IRAF 2.18."""

    name = "flat1d"
    package = "generic"
    description = "Make a flat field by dividing each line or column by its own fit."
    Params = Flat1dParams

    def plan(self, params: Flat1dParams) -> list[Step]:
        return [Step("fit", f"{params.function} order {params.order} along axis "
                            f"{params.axis}, sample {params.sample}", why=WHY["flat"]),
                Step("floor", f"1 where the fit is below {params.minflat:g}", why=WHY["low"]),
                Step("write", ", ".join(params.output), why=WHY["write"])]

    def execute(self, params: Flat1dParams) -> TaskResult:
        written, warnings, rows, text = run_fit1d(params, "flat", params.function, [],
                                                  "flat1d")
        data: dict = {"rows": rows}
        if text:
            data["text"] = text
        # Slits written one by one into the same flat are one output.
        return TaskResult(outputs=list(dict.fromkeys(written)), steps=self.plan(params),
                          data=data, warnings=warnings,
                          history=[f"flat1d: {len(rows)} image(s)"])


@register
class Background(Task[BackgroundParams]):
    """IRAF's background, imred/generic/background.cl: fit1d with the output of type
    difference -- the fit across the slit subtracted from each line. Checked pixel
    for pixel against IRAF 2.18."""

    name = "background"
    package = "generic"
    description = "Subtract a background fitted along the lines or columns."
    Params = BackgroundParams

    def plan(self, params: BackgroundParams) -> list[Step]:
        return [Step("fit", f"{params.function} order {params.order} along axis "
                            f"{params.axis}, sample {params.sample}", why=WHY["fit"]),
                Step("output", "difference", why=WHY["output"]),
                Step("write", ", ".join(params.output), why=WHY["write"])]

    def execute(self, params: BackgroundParams) -> TaskResult:
        written, warnings, rows, text = run_fit1d(params, "difference", params.function,
                                                  [], "background")
        data: dict = {"rows": rows}
        if text:
            data["text"] = text
        return TaskResult(outputs=written, steps=self.plan(params), data=data,
                          warnings=warnings, history=[f"background: {len(rows)} image(s)"])


@register
class Lineclean(Task[LinecleanParams]):
    """IRAF's lineclean, from images/imfit/src/t_lineclean.x: every line fitted with ICFIT
    and its rejected points replaced by the fit. Checked pixel for pixel against IRAF
    2.18."""

    name = "lineclean"
    package = "imfit"
    description = "Replace the points that stand out of each line by a fit to it."
    Params = LinecleanParams

    def plan(self, params: LinecleanParams) -> list[Step]:
        return [Step("fit", f"{params.function} order {params.order}, sample "
                            f"{params.sample}, {params.low_reject:g} sigmas below and "
                            f"{params.high_reject:g} above", why=WHY["clean"]),
                Step("replace", "the rejected points, by the fit", why=WHY["replace"]),
                Step("write", ", ".join(params.output), why=WHY["write"])]

    def execute(self, params: LinecleanParams) -> TaskResult:
        written, warnings, rows, text = run_fit1d(params, "clean", params.function, [],
                                                  "lineclean")
        if not params.low_reject and not params.high_reject:
            warnings.append(advice.warn("nothing was rejected: both limits are 0",
                                        "give --low-reject, --high-reject or both"))
        data: dict = {"rows": rows}
        if text:
            data["text"] = text
        return TaskResult(outputs=written, steps=self.plan(params), data=data,
                          warnings=warnings, history=[f"lineclean: {len(rows)} image(s)"])


@register
class Imsurfit(Task[ImsurfitParams]):
    """IRAF's imsurfit, from images/imfit/src and math/surfit: a surface fitted to the good
    regions of an image. Checked pixel for pixel against IRAF 2.18."""

    name = "imsurfit"
    package = "imfit"
    description = "Fit a surface to images: write it, or take it off, or divide by it."
    Params = ImsurfitParams

    def plan(self, params: ImsurfitParams) -> list[Step]:
        where = params.regions
        if where != "all":
            key = "circle" if where == "invcircle" else where
            where += f" {getattr(params, key)}"
        boxes = params.xmedian > 1 or params.ymedian > 1
        if boxes:
            where += f", medians of {params.xmedian} x {params.ymedian} boxes"
        steps = [Step("regions", where, why=WHY["regions"]),
                 Step("fit", f"{params.function} of orders {params.xorder} and "
                             f"{params.yorder}"
                      + ("" if params.cross_terms else ", no cross terms"),
                      why=WHY["surface"])]
        if params.niter and (params.lower or params.upper) and not boxes:
            steps.append(Step("reject", f"{params.lower:g} sigmas below and "
                                        f"{params.upper:g} above, {params.niter} times at "
                                        "most", why=WHY["surface reject"]))
        return [*steps, Step("write", params.type_output, why=WHY["surface output"])]

    def execute(self, params: ImsurfitParams) -> TaskResult:
        import numpy as np

        from ..core import images, imsum, mef, pixels
        from ..core import imsurfit as core

        spec = core.Spec(**{k: getattr(params, k) for k in core.Spec.__dataclass_fields__})
        warnings = []
        if spec.type_output == "clean":
            if spec.median:
                advice.fail("Clean option and median processing are exclusive.",
                            "leave --xmedian and --ymedian at 1 to clean")
            if spec.niter <= 0:
                advice.fail("Clean option requires non-zero niter.", "give --niter 1 or more")
            if spec.lower <= 0 and spec.upper <= 0:
                advice.fail("Clean option requires non-zero sigma.",
                            "give --lower, --upper or both")
        elif spec.median and spec.niter > 0:
            warnings.append(advice.warn(
                "no pixel was rejected: medians and rejection do not go together",
                "the medians already leave out what stands out; or leave --xmedian and "
                "--ymedian at 1 to reject"))
        ins, given, outs = _pairs(params.input, params.output)
        region = "circle" if params.regions == "invcircle" else params.regions
        text_of = "" if region == "all" else getattr(params, region)
        written, rows, text = [], [], []
        for inspec, name, output in zip(ins, given, outs, strict=True):
            hdul, hdu = images.open_hdu(images.ImageSpec(inspec.path, inspec.extension))
            try:
                stored, header = np.array(hdu.data), images.inherited(hdul, hdu)
            finally:
                hdul.close()
            if inspec.section:
                cut = pixels.parse_section(inspec.section.strip("[]"), stored.shape)
                pixels.section_header(header, pixels.section_geometry(cut, stored.shape))
                stored = stored[cut]
            if stored.ndim > 2:
                advice.fail(f"{name} has {stored.ndim} axes: a surface is fitted to an image",
                            "give one plane, as in 'cube.fits[*,*,1]'")
            data = np.ascontiguousarray(imsum.convert(imsum.ieee_in(stored), np.float32))
            data = data if data.ndim == 2 else data[None, :]
            good = core.good_regions(params.regions, text_of, data.shape)
            out, rejected, says = core.imsurfit(data, spec, good)
            text += says
            if params.pixtype:
                out = images.as_type(out, params.pixtype)
            else:
                if stored.dtype.kind in "iu" and spec.type_output == "response":
                    warnings.append(advice.problem(
                        f"{output}: the ratio was written in integers, as {name} is, and "
                        "lost its decimals", "run again with --pixtype real"))
                out = imsum.convert(out, stored.dtype)
            header.add_history(f"imsurfit: {spec.type_output} of a {spec.function} of orders "
                               f"{spec.xorder} {spec.yorder}, regions {params.regions}")
            path, section = _output(output)
            if section:
                advice.fail(f"{output}: imsurfit writes whole images",
                            "give a name without a section")
            files, notes = mef.save(path, out.reshape(stored.shape), header, None, None,
                                    keep_type=True)
            warnings += notes
            written += files
            rows.append({"input": name, "output": output, "type": spec.type_output,
                         "rejected": rejected})
        data = {"rows": rows}
        if text:
            data["text"] = text
        return TaskResult(outputs=written, steps=self.plan(params), data=data,
                          warnings=warnings, history=[f"imsurfit: {len(rows)} image(s)"])
