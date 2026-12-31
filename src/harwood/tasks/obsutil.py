"""IRAF's obsutil package, its small tasks: bitcount, findgain, shutcor and pairmass.

From iraf-community 2.18, noao/obsutil/src (core/obsutil.py names the files). See
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult
from .protools import _specs

WHY = {
    "bits": "A converter that works gives each low bit as many zeros as ones. One that is "
            "always 0, or always 1, is stuck, and the levels it should tell apart are lost.",
    "difference": "Two frames of the same light differ only by noise: what the detector does "
                  "the same way every time cancels out.",
    "clip": "Cosmic rays and bad pixels make the scatter larger, and the gain smaller.",
    "gain": "Photons scatter as the square root of their number, and the gain is the one that "
            "makes the scatter in ADU fit that. The biases' part is taken out first.",
    "levels": "Each flat's level, against the exposure time its header has.",
    "line": "The level grows in a straight line with the time the shutter was really open. "
            "Where the line reaches zero light is how far the header's time is off.",
    "curve": "The hour angle at each time gives the zenith distance, and that the airmass, "
             "with the coordinates precessed to the date.",
}


# ------------------------------------------------------------ bitcount

class BitcountParams(TaskParams):
    images: list[str] = Field(..., description="Images of integers.",
                              json_schema_extra={"positional": True})
    grandtotal: bool = Field(False, description="One count for all the images together.")
    leftzeroes: bool = Field(True, description="Count the zeros to the left of each pixel's "
                                               "highest 1.")
    verbose: bool = Field(True, description="The table; without it, only the zeros and the "
                                            "ones of each bit.")


_NAMES = {"ushort": "unsigned short", "int": "integer"}


@register
class Bitcount(Task[BitcountParams]):
    """IRAF's bitcount, from noao/obsutil/src/t_bitcount.x."""

    name = "bitcount"
    package = "obsutil"
    description = "How many pixels have each bit at 0 and at 1."
    Params = BitcountParams

    def plan(self, params: BitcountParams) -> list[Step]:
        return [Step("count", "all the images together" if params.grandtotal
                     else "each image", why=WHY["bits"])]

    def execute(self, params: BitcountParams) -> TaskResult:
        from ..core import images, obsutil

        specs = _specs(params.images)
        lines, rows, kinds, warnings = [], [], [], []
        if params.grandtotal and params.verbose:
            lines += ["", "Grand totals for:", ""]
        total = None
        for spec in specs:
            kind = images.iraf_type(images.read_header(spec))
            if kind in ("real", "double"):
                advice.fail(f"{spec}: image pixels aren't integers",
                            "give the image as the camera wrote it: once it is processed, "
                            "its bits say nothing of the converter")
            kinds.append(kind)
            data = images.as_type(images.read(spec)[0], kind)
            zeros, ones = obsutil.bitcount(data, params.leftzeroes)
            if params.verbose:
                axes = ",".join(str(n) for n in (*reversed(data.shape), 1)[:max(2, data.ndim)])
                lines.append(f"{spec}[{axes}][{_NAMES.get(kind, kind)}], npix={data.size}:")
            if params.grandtotal:
                if total is None:
                    total = [zeros, ones, data.size, data.dtype.kind == "u", str(spec)]
                    continue
                size = max(len(zeros), len(total[0]))
                for k, new in enumerate((zeros, ones)):
                    wide = [0] * size
                    for old in (total[k], new):
                        for bit, count in enumerate(old):
                            wide[bit] += int(count)
                    total[k] = wide
                total[2] += data.size
                total[3] = data.dtype.kind == "u"
                continue
            rows.append(self._table(lines, zeros, ones, data.size,
                                    data.dtype.kind == "u", params.verbose, str(spec)))
        if total is not None:
            if len(set(kinds)) > 1:
                warnings.append(advice.warn(
                    "the images have different pixel types",
                    "count each type apart: the last bit of one is not that of another"))
            rows.append(self._table(lines, *total[:4], params.verbose, "all"))
        for row in rows:
            stuck = [f"{bit} always {'0' if o == 0 else '1'}" for bit, (z, o)
                     in enumerate(zip(row["zeros"], row["ones"], strict=True))
                     if bit < 8 and params.leftzeroes and (z == 0 or o == 0)]
            if stuck:
                warnings.append(advice.warn(
                    f"{row['image']}: bit {', '.join(stuck)}",
                    "look at another exposure with more light: if it is still so, the "
                    "converter is losing that bit, or the image was multiplied"))
        return TaskResult(data={"rows": rows}, stdout=lines, steps=self.plan(params),
                          warnings=warnings)

    @staticmethod
    def _table(lines, zeros, ones, size, unsigned, verbose, name) -> dict:
        import numpy as np

        from ..core.iraffmt import printf

        def percent(count, whole):
            share = np.float32(np.float32(100.0) * np.float32(count)) / np.float32(whole)
            return printf(float(share), "f", 1, 5).rjust(5)

        bits = len(zeros)
        if verbose:
            lines += ["", "  bit     0's       1's     %0's    %1's",
                      "  ---     ---       ---     ----    ----"]
            for bit in range(bits):
                sign = "  (sign bit)" if bit == bits - 1 and not unsigned else ""
                lines.append(f"  {bit:2d}  {int(zeros[bit]):8d}  {int(ones[bit]):8d}   "
                             f"{percent(zeros[bit], size)}   "
                             f"{percent(ones[bit], size)}{sign}")
            z, o = int(sum(zeros)), int(sum(ones))
            lines += ["       -------   -------    ----    ----",
                      f"    {z:10d}{o:10d}   {percent(z, size * bits)}   "
                      f"{percent(o, size * bits)}", "", ""]
        else:
            lines += [f"{int(z)}\t{int(o)}" for z, o in zip(zeros, ones, strict=True)]
        return {"image": name, "zeros": [int(z) for z in zeros],
                "ones": [int(o) for o in ones]}


# ------------------------------------------------------------ findgain

class _Statistics(TaskParams):
    nclip: int = Field(3, ge=0, description="Passes of clipping.")
    lsigma: float = Field(4.0, gt=0, description="Leave out what is this many sigma below.")
    usigma: float = Field(4.0, gt=0, description="Leave out what is this many sigma above.")


class FindgainParams(_Statistics):
    flat1: str = Field(..., description="A flat.", json_schema_extra={"positional": True})
    flat2: str = Field(..., description="Another, of the same light.",
                       json_schema_extra={"positional": True})
    zero1: str = Field(..., description="A bias.", json_schema_extra={"positional": True})
    zero2: str = Field(..., description="Another.", json_schema_extra={"positional": True})
    section: str = Field("", description="The part measured, as [100:400,100:400]: evenly "
                                         "lit and with no defects.")
    center: Literal["mean", "midpt", "mode"] = Field("mean", description="What the level is.")
    binwidth: float = Field(0.1, gt=0, description="The histogram's bin, in sigma, for midpt "
                                                   "and mode.")
    verbose: bool = Field(True, description="Say it all; without it, only the two numbers.")


def _part(name: str, section: str):
    spec = _specs([f"{name}{section}"])
    if len(spec) != 1:
        advice.fail(f"'{name}' is {len(spec)} images, and one is wanted", "name one image")
    return spec[0]


@register
class Findgain(Task[FindgainParams]):
    """IRAF's findgain, from noao/obsutil/src/findgain.cl."""

    name = "findgain"
    package = "obsutil"
    description = "The gain and the read noise, from two flats and two biases."
    Params = FindgainParams

    def plan(self, params: FindgainParams) -> list[Step]:
        return [Step("subtract", f"{params.flat1} - {params.flat2}, {params.zero1} - "
                                 f"{params.zero2}", why=WHY["difference"]),
                Step("measure", f"the {params.center} and the scatter, {params.nclip} passes",
                     why=WHY["clip"]),
                Step("gain", "from the levels over the scatter", why=WHY["gain"])]

    def execute(self, params: FindgainParams) -> TaskResult:
        from ..core import images, obsutil
        from .imutil import imstat

        names = [_part(n, params.section) for n in (params.flat1, params.flat2,
                                                    params.zero1, params.zero2)]
        planes = [images.read(spec)[0] for spec in names]
        for spec, plane in zip(names[1:], planes[1:], strict=True):
            if plane.shape != planes[0].shape:
                advice.fail(f"{spec} does not have the size of {names[0]}",
                            "give four frames of the same detector, read the same way")

        def measure(data, field):
            return imstat(data, (field, "stddev"), None, None, params.nclip, params.lsigma,
                          params.usigma, params.binwidth)

        levels = [measure(plane, params.center)[params.center] for plane in planes]
        scatter = [measure(_minus(planes[k], planes[k + 1]), params.center)["stddev"]
                   for k in (0, 2)]
        if None in levels or None in scatter:
            advice.fail("no pixel is left to measure", "clip less: --nclip 0")
        try:
            gain, noise = obsutil.gain_and_noise(levels[:2], levels[2:], *scatter)
        except ZeroDivisionError as error:
            advice.fail(f"no gain: {error}",
                        "check that the flats are two exposures, and not the same file, and "
                        "that they have light")
        warnings = []
        if gain <= 0:
            warnings.append(advice.warn(f"a gain of {gain:g} makes no sense",
                                        "check the order: the two flats, then the two biases"))
        if abs(levels[0] - levels[1]) > 0.1 * abs(levels[0] - levels[2]):
            warnings.append(advice.warn(
                f"the flats' levels are {levels[0]:.6g} and {levels[1]:.6g}",
                "use two of the same exposure: the pattern of the detector only cancels out "
                "when the light is the same"))
        if params.verbose:
            lines = ["FINDGAIN:",
                     f"  center = {params.center}, binwidth = {params.binwidth:g}",
                     f"  nclip = {params.nclip}, lsigma = {params.lsigma:g}, "
                     f"usigma = {params.usigma:g}", "",
                     f"  Flats      = {names[0]}  &  {names[1]}",
                     f"  Zeros      = {names[2]}  &  {names[3]}",
                     f"  Gain       = {gain:5.2f} electrons per ADU",
                     f"  Read noise = {noise:5.2f} electrons"]
        else:
            lines = [f"{gain:5.2f}\t{noise:5.2f}"]
        return TaskResult(data={"gain": gain, "readnoise": noise, "levels": levels,
                                "scatter": scatter},
                          stdout=lines, steps=self.plan(params), warnings=warnings)


def _minus(a, b):
    """imarith's, in single precision: whole numbers of up to 24 bits are exact in it."""
    import numpy as np

    return np.asarray(a, np.float32) - np.asarray(b, np.float32)


# ------------------------------------------------------------- shutcor

class ShutcorParams(_Statistics):
    images: list[str] = Field(..., description="Flats of several exposure times, four or "
                                               "more, with the overscan subtracted.",
                              json_schema_extra={"positional": True})
    section: str = Field("[*,*]", description="The part measured.")
    center: Literal["mean", "midpt", "mode"] = Field("mode", description="What the level is.")
    exposure: str = Field("exptime", description="The keyword of the exposure time.")
    verbose: bool = Field(True, description="Show the fit too.")


@register
class Shutcor(Task[ShutcorParams]):
    """IRAF's shutcor, from noao/obsutil/src/shutcor.cl, and polyfit's line."""

    name = "shutcor"
    package = "obsutil"
    description = "How late or early the shutter is, from flats of several exposure times."
    Params = ShutcorParams

    def plan(self, params: ShutcorParams) -> list[Step]:
        return [Step("measure", f"the {params.center} of each, in {params.section}",
                     why=WHY["levels"]),
                Step("fit", f"level against {params.exposure}, a straight line",
                     why=WHY["line"])]

    def execute(self, params: ShutcorParams) -> TaskResult:
        from ..core import images, obsutil
        from ..core.iraffmt import printf
        from .ccdred import _instrument
        from .imutil import imstat

        whole = _specs(params.images)
        if len(whole) < 4:
            advice.fail("You need a minimum of four images!",
                        "take flats of the same lamp with exposures from very short to long")
        specs = whole
        if params.section.strip() not in ("", "[*,*]"):
            specs = _specs([f"{spec}{params.section.strip()}" for spec in whole])
        lines, times, levels, warnings, flattened = [], [], [], [], []
        overscan = _instrument().keyword("overscan")
        flatcor = _instrument().keyword("flatcor")
        for spec in specs:
            data, header = images.read(spec)
            if params.exposure.upper() not in header:
                advice.fail(f"{spec} has no {params.exposure.upper()}",
                            "name the keyword of the exposure time with --exposure")
            if not str(header.get(overscan, "")).strip():
                advice.fail(f"{spec} is not overscan corrected! (Check with ccdlist)",
                            "subtract it with harwood ccdproc: the level of the bias would "
                            "be taken for light")
            seconds = float(header[params.exposure.upper()])
            if seconds <= 0:
                advice.fail(f"{spec} has zero exposure time!", "leave the biases out")
            if str(header.get(flatcor, "")).strip():
                flattened.append(str(spec))
                lines.append(f"{spec} is flat fielded")
            times.append(seconds)
            levels.append(imstat(data, (params.center,), None, None, params.nclip,
                                 params.lsigma, params.usigma)[params.center])
        if None in levels:
            advice.fail("no pixel is left to measure in "
                        f"{specs[levels.index(None)]}", "clip less: --nclip 0")
        if flattened:
            warnings.append(advice.warn(f"{', '.join(flattened)}: already divided by a flat",
                                        "it does no harm if the flat's exposure was long"))
        try:
            fit = obsutil.line_fit(times, levels)
            value, error = obsutil.shutter(fit)
        except ZeroDivisionError:
            advice.fail("no line goes through these levels",
                        "give exposures of different times, whose level grows with the time")
        if params.verbose:
            lines.append("")
        lines.append(f"Shutter correction = {value:.3f} +/- {error:.3f} seconds")
        if params.verbose:
            def g(number):
                return printf(float(number), "g", None, 7)

            a, b = fit["coefficients"]
            sa, sb = fit["errors"]
            lines += ["", f"Information about the {params.center} versus {params.exposure} "
                          "fit:", "", "       intercept        slope     (and errors)"]
            body = ["  ".join(printf(float(v), "g", 7, 12).rjust(12) for v in pair)
                    for pair in ((a, b), (sa, sb))]
            ftest = "UNDEF" if fit["ftest"] is None else g(fit["ftest"])
            body += ["", f"chi sqr: {g(fit['chisqr'])}   ftest: {ftest}   correlation: "
                         f"{g(fit['correlation'])}",
                     f" nr pts: {g(len(times))}   std dev res: {fit['scatter']:.6g}", "",
                     "x(data)     y(calc)     y(data)"]
            body += [f"{g(x)}     {g(c)}     {g(y)}"
                     for x, c, y in zip(times, fit["fitted"], levels, strict=True)]
            lines += [f"    {line}" if line else "" for line in body] + [""]
        return TaskResult(
            data={"correction": value, "error": error, "intercept": fit["coefficients"][0],
                  "slope": fit["coefficients"][1],
                  "rows": [{"image": str(s), "exposure": t, "level": v}
                           for s, t, v in zip(specs, times, levels, strict=True)]},
            stdout=lines, steps=self.plan(params), warnings=warnings)


# ------------------------------------------------------------ pairmass

class PairmassParams(TaskParams):
    ra: str = Field(..., description="Right ascension, hours, as 17:17:07 or 17.285.",
                    json_schema_extra={"positional": True})
    dec: str = Field(..., description="Declination, degrees.",
                     json_schema_extra={"positional": True})
    year: int = Field(..., description="The night: its year.",
                      json_schema_extra={"positional": True})
    month: int = Field(..., ge=1, le=12, description="Its month.",
                       json_schema_extra={"positional": True})
    day: int = Field(..., ge=1, le=31, description="Its day.",
                     json_schema_extra={"positional": True})
    epoch: float | None = Field(2000.0, description="Epoch of the coordinates; none, they "
                                                    "are of the date.")
    observatory: str = Field("", description="The site, as in harwood observatory; empty is "
                                             "this reduction's.")
    timesys: Literal["universal", "standard", "sidereal"] = Field(
        "standard", description="The time along the plot: UT, the site's, or sidereal.")
    resolution: float = Field(4.0, ge=0.25, description="Points per hour.")
    listout: bool = Field(False, description="A list, and no plot.")
    wx1: float = Field(-7.0, description="Left of the plot, hours; before midnight is "
                                         "negative.")
    wx2: float = Field(7.0, description="Right of the plot; not above wx1, the whole day.")
    wy1: float = Field(0.0, description="Bottom of the plot.")
    wy2: float = Field(5.0, description="Top of the plot, and the list's largest airmass.")
    device: str = Field("stdgraph", description="stdgraph: the window when there is a "
                                                "screen, else an SVG in this run's "
                                                "directory; a name ending in .svg writes "
                                                "there.")


@register
class Pairmass(Task[PairmassParams]):
    """IRAF's pairmass, from noao/obsutil/src/pairmass/t_pairmass.x."""

    name = "pairmass"
    package = "obsutil"
    description = "The airmass of an object through a night, plotted or listed."
    Params = PairmassParams

    def plan(self, params: PairmassParams) -> list[Step]:
        return [Step("airmass", f"{params.year}-{params.month:02d}-{params.day:02d}, "
                                f"{params.resolution:g} points an hour", why=WHY["curve"])]

    def execute(self, params: PairmassParams) -> TaskResult:
        import datetime

        from ..core import graph as graphmod
        from ..core import observatory, obsutil
        from ..core.iraffmt import dtoc, printf
        from .imutil import _plot

        def angle(text, name, limit):
            sign = -1 if text.strip().startswith("-") else 1
            try:
                parts = [abs(float(p)) for p in text.strip().split(":")]
                value = sign * sum(p / 60 ** k for k, p in enumerate(parts))
            except ValueError:
                value = None
            if value is None or not limit[0] <= value <= limit[1]:
                advice.fail(f"{text} is not a {name}",
                            f"give it from {limit[0]} to {limit[1]}, as 17:17:07 or 17.285")
            return value

        ra = angle(params.ra, "right ascension", (0, 24))
        dec = angle(params.dec, "declination", (-90, 90))
        try:
            datetime.date(params.year, params.month, params.day)
        except ValueError:
            advice.fail(f"there is no day {params.year}-{params.month}-{params.day}",
                        "give the year, the month and the day, in this order")
        site = (observatory.find(params.observatory) if params.observatory
                else observatory.default())
        if site is None:
            advice.fail(f"no observatory called '{params.observatory}'"
                        if params.observatory else "no observatory was given",
                        "give --observatory; `harwood observatory list` has their names")
        times, masses = obsutil.airmass_curve(ra, dec, params.epoch, params.year,
                                              params.month, params.day, site, params.timesys,
                                              params.resolution)
        epoch = "INDEF" if params.epoch is None else printf(params.epoch, "g", None, None)
        title = [f"Airmass for {params.month}/{params.day}/{params.year}", site.name,
                 f"RA={dtoc(ra, 1, 'h')}, Dec={dtoc(dec, 1, 'h')} ({epoch})"]
        top = params.wy2 if params.wy2 >= 1 else 5.0
        shown = [(float(t), float(m)) for t, m in zip(times, masses, strict=True)
                 if 0 <= t < 24 and m <= top]
        data = {"rows": [{"time": t, "airmass": m} for t, m in shown],
                "site": site.name}
        warnings = []
        if not shown:
            warnings.append(advice.warn(
                f"it never gets above airmass {top:g} from {site.name} that day",
                "check the declination's sign and the site"))
        if params.listout:
            lines = [*title, f"Time System={params.timesys.capitalize()}", ""]
            lines += [f"{dtoc(t, 0, 'm'):>6s}\t{m:8.4f}" for t, m in shown]
            return TaskResult(data=data, stdout=lines, steps=self.plan(params),
                              warnings=warnings)
        g = graphmod.Graph(title, f"{params.timesys.capitalize()} Time", "Airmass")
        x1, x2 = (params.wx1, params.wx2) if params.wx2 > params.wx1 else (0.0, 24.0)
        y1, y2 = ((params.wy1, params.wy2) if params.wy2 > params.wy1
                  else (float(masses.min()), float(masses.max())))
        g.window = (x1, x2, y1, y2)
        g.line(times, masses, 1, 1)
        where = _plot(g, params.device, f"pairmass · {site.name}", "pairmass.svg",
                      task="pairmass")
        return TaskResult(data=data, steps=self.plan(params), warnings=warnings, stdout=[],
                          outputs=[where] if where else [])
