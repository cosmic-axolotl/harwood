"""nproto's tools for planning and for lists: findthresh, skysep and skygroup."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult

WHY = {
    "noise": "The sky's photons and the detector's reading add up in quadrature: "
             "sqrt(level x gain + readnoise^2) / gain, in counts. It is the sigma daofind and "
             "phot want, before there is an image to measure it in.",
    "compare": "A measured sigma larger than the computed one says that something else is in "
               "the section: stars, a gradient, fringes, or a gain that is not right.",
    "chord": "From the chord between the two directions, which stays exact for points very "
             "close together and across 0h.",
    "group": "Each member is within the separation of another, so a group may be much wider "
             "than the separation: a row of fields that overlap is one group.",
}


def _angle(text: str, what: str, hours: bool = False) -> float:
    """A coordinate in degrees, from hours or degrees, sexagesimal or not."""
    from ..core import iraffmt

    word = str(text).strip()
    value = iraffmt.ctod(word) if re.fullmatch(
        r"[-+]?[\d.]+(:[\d.]+){0,2}([eEdD][-+]?\d+)?", word) else None
    if value is None:
        advice.fail(f"cannot read the {what} '{text}'", "write it as 12:30:45.6 or 12.5127")
    return value * 15.0 if hours else value


# --------------------------------------------------------------- findthresh

class FindthreshParams(TaskParams):
    data: float | None = Field(None, description="The level of the sky, in counts. Left out, "
                                                 "it is measured in --images.",
                               json_schema_extra={"positional": True})
    images: str = Field("", description="Images to measure the level and the sigma in, when "
                                        "no level is given.")
    section: str = Field("", description="The part of each image to measure, as "
                                         "'[100:200,100:200]': without stars or bad columns.")
    center: Literal["mean", "midpt", "mode"] = Field(
        "mean", description="What the level is: imstatistics' mean, median or mode.")
    binwidth: float = Field(0.1, gt=0, description="Bins of the histogram for midpt and mode, "
                                                   "in sigma.")
    gain: str | float | None = Field(
        None, description="The detector's gain, in electrons per count, or the keyword of "
                          "--images that has it. Left out, their GAIN.")
    readnoise: str | float | None = Field(
        None, description="The read noise, in electrons, or the keyword that has it. Left "
                          "out, RDNOISE.")
    nframes: int = Field(1, ge=1, description="How many frames were added or averaged.")
    coaddtype: Literal["average", "sum"] = Field("average", description="How they were.")
    verbose: bool = Field(True, description="Say what each number is. Without it, one line "
                                            "for each: computed, measured.")


@register
class Findthresh(Task[FindthreshParams]):
    """IRAF's findthresh, from noao/nproto/findthresh.cl. Checked against IRAF 2.18."""

    name = "findthresh"
    package = "nproto"
    description = "The noise a level of sky should have, from the gain and the read noise."
    Params = FindthreshParams

    def plan(self, params: FindthreshParams) -> list[Step]:
        gain = "GAIN" if params.gain is None else params.gain
        readnoise = "RDNOISE" if params.readnoise is None else params.readnoise
        steps = [Step("compute", f"gain {gain}, read noise {readnoise}, "
                                 f"{params.nframes} frame(s)", why=WHY["noise"])]
        if params.data is None:
            steps.insert(0, Step("measure", f"{params.images} {params.section}".strip(),
                                 why=WHY["compare"]))
        return steps

    @staticmethod
    def _number(given, option: str, keyword: str, header) -> float:
        """A number, or what the header's keyword says."""
        name = keyword if given is None else str(given).strip()
        try:
            return float(name)
        except ValueError:
            pass
        try:
            return float(header[name])
        except (KeyError, TypeError, ValueError):
            advice.fail(f"--{option} not given" if given is None else
                        f"--{option} {name}: not a number, nor a keyword of the image",
                        "both are in the detector's sheet: --gain 2.3 --readnoise 13")

    def execute(self, params: FindthreshParams) -> TaskResult:
        import math

        from ..core import images, iraffmt
        from ..core.objmasks import _nint
        from .imutil import imstat

        def rounded(value: float) -> float:
            return _nint(value * 1000.0) / 1000.0

        def noise(level: float) -> float:
            square = level * gain + readnoise ** 2
            if square < 0:
                advice.fail(f"a level of {level:g} counts has no noise to compute",
                            "give the level before the sky or the overscan was taken off")
            return rounded(math.sqrt(square) / gain)

        if params.data is None and not params.images:
            advice.fail("no level and no image given",
                        "findthresh 100 --gain 2.3 --readnoise 13, or --images 'data*.fits'")
        specs = [] if params.data is not None else images.expand([params.images])
        header = images.read_header(specs[0]) if specs else {}
        gain = self._number(params.gain, "gain", "GAIN", header)
        readnoise = self._number(params.readnoise, "readnoise", "RDNOISE", header)
        if gain <= 0 or readnoise < 0:
            advice.fail(f"a gain of {gain:g} and a read noise of {readnoise:g} cannot be",
                        "the gain is above zero, and the read noise is not below it")
        text, rows = [], []
        if params.nframes > 1:
            readnoise *= math.sqrt(params.nframes)
            if params.coaddtype == "average":
                gain *= params.nframes
            if params.verbose:
                text += [f"effective gain      = {gain:.12g} (electrons/ADU)",
                         f"effective readnoise = {readnoise:.12g} (electrons)", ""]
        if params.data is not None:
            value = noise(params.data)
            rows.append({"level": params.data, "computed": value})
            text.append(f"   sigma (computed) = {value:.12g} (ADU)" if params.verbose
                        else f"{value:.12g}")
        else:
            for spec in specs:
                section = params.section.strip().strip("[]")
                if section:
                    spec = images.ImageSpec(spec.path, spec.extension, section)
                pixels, _ = images.read(spec)
                got = imstat(pixels, (params.center, "stddev"), binwidth=params.binwidth)
                level, sigma = got[params.center], got["stddev"]
                if not (math.isfinite(level) and math.isfinite(sigma)):
                    advice.fail(f"cannot measure the {params.center} of {spec}",
                                "give a section with more pixels, or --center mean")
                # The script reads what imstatistics prints.
                level, sigma = (float(iraffmt.g(v)) for v in (level, sigma))
                value, sigma = noise(level), rounded(sigma)
                rows.append({"image": str(spec), "level": level, "computed": value,
                             "measured": sigma})
                text += [f"   sigma (computed) = {value:.12g} (ADU)",
                         f"         (measured) = {sigma:.12g} (ADU)", ""] if params.verbose \
                    else [f"{value:.12g}\t{sigma:.12g}"]
        return TaskResult(data={"text": text, "values": rows}, steps=self.plan(params))


# ------------------------------------------------------------------- skysep

class SkysepParams(TaskParams):
    ra1: str = Field(..., description="Right ascension of the first point.",
                     json_schema_extra={"positional": True})
    dec1: str = Field(..., description="Its declination, in degrees.",
                      json_schema_extra={"positional": True})
    ra2: str = Field(..., description="Right ascension of the second point.",
                     json_schema_extra={"positional": True})
    dec2: str = Field(..., description="Its declination, in degrees.",
                      json_schema_extra={"positional": True})
    raunit: Literal["hr", "deg"] = Field("hr", description="The right ascensions are in hours "
                                                           "or in degrees.")
    verbose: bool = Field(False, description="Write the two points next to the separation.")


@register
class Skysep(Task[SkysepParams]):
    """IRAF's skysep, from noao/nproto/skysep.cl. Checked against IRAF 2.18."""

    name = "skysep"
    package = "nproto"
    description = "The separation of two points of the sky, in arcseconds."
    Params = SkysepParams

    def plan(self, params: SkysepParams) -> list[Step]:
        return [Step("measure", f"({params.ra1}, {params.dec1}) to ({params.ra2}, "
                                f"{params.dec2})", why=WHY["chord"])]

    def execute(self, params: SkysepParams) -> TaskResult:
        from ..core import iraffmt, skygroup

        hours = params.raunit == "hr"
        r1, r2 = (_angle(v, "right ascension", hours) for v in (params.ra1, params.ra2))
        d1, d2 = (_angle(v, "declination") for v in (params.dec1, params.dec2))
        sep = skygroup.separation(r1, d1, r2, d2)
        if not params.verbose:
            return TaskResult(data={"separation": sep}, steps=self.plan(params))
        points = [f"({iraffmt.dtoc(r, 2, 'H')}, {iraffmt.dtoc(d, 1, 'h')})"
                  for r, d in ((r1, d1), (r2, d2))]
        return TaskResult(data={"text": [f"{sep:.2f} arcsec = {points[0]} - {points[1]}"],
                                "values": [{"separation": sep}]}, steps=self.plan(params))


# ----------------------------------------------------------------- skygroup

class SkygroupParams(TaskParams):
    input: str = Field(..., description="A text file: right ascension, declination, and "
                                        "anything else, usually an image's name.",
                       json_schema_extra={"positional": True})
    output: str = Field(..., description="The root of the output's names: output_001, "
                                         "output_002... and output itself, the list of them.",
                        json_schema_extra={"positional": True})
    extn: str = Field("", description="What the names end in, its period included: '.lis'.")
    sep: float = Field(60.0, gt=0, description="Arcseconds: closer than this to a member of a "
                                               "group is in the group.")
    raunit: Literal["hr", "deg"] = Field("hr", description="The right ascensions are in hours "
                                                           "or in degrees.")
    keepcoords: bool = Field(True, description="Write the coordinates too. Without it, only "
                                               "what follows them: lists to use as @file.")
    raformat: str = Field("%.2h", description="How to write the right ascension. %.2H turns "
                                              "degrees into hours.")
    decformat: str = Field("%.1h", description="How to write the declination.")


@register
class Skygroup(Task[SkygroupParams]):
    """IRAF's skygroup, from noao/nproto/skygroup.cl, with the groups its manual describes.
    Checked against IRAF 2.18 where the script finds them too."""

    name = "skygroup"
    package = "nproto"
    description = "Divide a list of coordinates into groups that are close on the sky."
    Params = SkygroupParams

    def plan(self, params: SkygroupParams) -> list[Step]:
        return [Step("group", f"{params.input}: within {params.sep:g} arcsec of another",
                     why=WHY["group"]),
                Step("write", f"{params.output}_001{params.extn}...")]

    def _read(self, params):
        hours = params.raunit == "hr"
        try:
            lines = Path(params.input).read_text(encoding="utf-8").splitlines()
        except OSError as error:
            advice.fail(f"Cannot open file ({params.input}): {error.strerror}",
                        "check the name of the list")
        points = []
        for number, line in enumerate(lines, 1):
            words = line.split(None, 2)
            if not words or words[0].startswith("#"):
                continue
            if len(words) < 2:
                advice.fail(f"{params.input}, line {number}: no declination",
                            "write the right ascension, the declination and then the rest")
            ra, dec = (_angle(word, f"coordinate at line {number}") for word in words[:2])
            turn = 24.0 if hours else 360.0
            if not 0 <= ra <= turn or not -90 <= dec <= 90:
                advice.fail(f"{params.input}, line {number}: ({words[0]}, {words[1]}) is not "
                            "on the sky", f"the right ascension goes from 0 to {turn:g} with "
                                       f"--raunit {params.raunit}")
            points.append((ra, dec, words[2].rstrip() if len(words) > 2 else ""))
        if not points:
            advice.fail("No data or badly formated data",
                        "write the right ascension, the declination and then the rest")
        return points

    def execute(self, params: SkygroupParams) -> TaskResult:
        from ..core import iraffmt, skygroup

        points = self._read(params)
        try:
            formats = iraffmt.Format(params.raformat), iraffmt.Format(params.decformat)
        except ValueError as error:
            advice.fail(str(error), "the defaults are %.2h and %.1h")
        root = Path(params.output)
        whole = root.with_name(root.name + params.extn)
        # Sublists of an earlier run would be taken for this one's.
        name = re.compile(re.escape(root.name) + r"_\d{3,}" + re.escape(params.extn))
        old = [p for p in root.parent.glob("*") if name.fullmatch(p.name)]
        if whole.exists() or old:
            advice.fail(f"Output files already exist: {(old or [whole])[0]}",
                        "remove them, or give another output name")
        root.parent.mkdir(parents=True, exist_ok=True)
        scale = 15.0 if params.raunit == "hr" else 1.0
        found = skygroup.groups([p[0] * scale for p in points], [p[1] for p in points],
                                params.sep)
        written = []
        for number, group in enumerate(found, 1):
            path = root.with_name(f"{root.name}_{number:03d}{params.extn}")
            lines = []
            for i in group:
                ra, dec, rest = points[i]
                lines.append(f"{formats[0](ra)} {formats[1](dec)} {rest}".rstrip()
                             if params.keepcoords else rest)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            written.append(path)
        # As the names are given: they are read from where the task was run.
        whole.write_text("".join(f"{p}\n" for p in written), encoding="utf-8")
        return TaskResult(outputs=[whole, *written], steps=self.plan(params),
                          data={"groups": len(found), "points": len(points),
                                "largest": max(len(g) for g in found)})
