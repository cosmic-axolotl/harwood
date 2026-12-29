"""twodspec.longslit's extinction, fluxcalib and fceval: a dispersion-corrected frame taken
above the atmosphere and to flux, and fitcoords' surfaces evaluated at points."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult, format_field, uncertainty_field
from .irred import INPUT, _lists, _real, _save, _target

OUTPUT = "One image for each input; the input's own name writes over it."
DISPAXIS = ("1 if the dispersion runs along the lines, 2 along the columns (IRAF's "
            "longslit.dispaxis). Left out, the DISPAXIS keyword.")

WHY = {
    "airmass": "How much air the light came through: AIRMASS, or worked out from the zenith "
               "distance or the hour angle, the declination and the latitude.",
    "extinct": "10^(0.4 x airmass x extinction), interpolated at each pixel's wavelength: "
               "blue light is scattered more, so the blue end grows more.",
    "sensitivity": "sensfunc's curve says how many counts a known flux gave, in magnitudes. "
                   "It is turned into a factor and interpolated at each pixel's wavelength.",
    "flux": "Divided by the exposure time and the width of a pixel in wavelength, the counts "
            "become a flux.",
    "read": "The surfaces fitcoords wrote: the wavelength, or the position along the slit, of "
            "every pixel of the untransformed frame.",
    "average": "Fits of the same axis are averaged, as transform does; an axis with no fit "
               "keeps the pixel's own coordinate.",
}


def _dispersion(header, shape, given):
    """The dispersion's axis (1-based), and the wavelengths of its first pixel and step, in
    real; and whether they are logarithms."""
    import numpy as np

    from ..core import longslit

    f32 = np.float32
    axis = longslit.dispersion_axis(header, given)
    if axis > len(shape):
        raise longslit.LongslitError(f"the dispersion axis is {axis} and the image has "
                                     f"{len(shape)}")

    def number(*keys) -> np.float32:
        for key in keys:
            if key in header:
                return f32(header[key])
        raise longslit.LongslitError(f"the header has no {keys[0]}")

    start, ref = number(f"CRVAL{axis}"), number(f"CRPIX{axis}")
    step = number(f"CDELT{axis}", f"CD{axis}_{axis}")
    if "DC-FLAG" not in header:
        raise longslit.LongslitError("the header has no DC-FLAG: the image has no wavelengths")
    return axis, start, ref, step, int(header["DC-FLAG"])


#: What to do about what _dispersion finds missing.
FIX = ("run transform on it first; if its wavelengths are right, add what is missing with "
       "hedit (DISPAXIS, or DC-FLAG: 0 for even steps in wavelength, 1 in its logarithm)")


def _along(factor, axis: int, ndim: int):
    """The factors of each wavelength, to multiply an image of ndim axes."""
    shape = [1] * ndim
    shape[ndim - axis] = -1
    return factor.reshape(shape)


# -------------------------------------------------------------- extinction

class ExtinctionParams(TaskParams):
    input: str = Field(..., description=INPUT, json_schema_extra={"positional": True})
    output: str = Field(..., description=OUTPUT, json_schema_extra={"positional": True})
    extinction: str = Field("onedstds$kpnoextinct.dat", description="Extinction curve for the "
                                                                    "site.")
    airmass: float | None = Field(None, gt=0, description="Airmass. Read from the header when "
                                                          "left out.")
    dispaxis: Literal[1, 2] | None = Field(None, description=DISPAXIS)
    uncertainty: Literal["VAR", "ERR", "UNCERT"] = uncertainty_field()
    format: Literal["harwood", "iraf"] = format_field()


def _angle(header, key: str) -> float:
    """A number of the header, sexagesimal or not, in real, as imgetr reads it."""
    import numpy as np

    from ..core import iraffmt

    value = header.get(key)
    if isinstance(value, str):
        value = iraffmt.ctod(value)
    if value is None or isinstance(value, bool):
        raise KeyError(key)
    return np.float32(value)


def _airmass(header) -> tuple[float, dict]:
    """img_airmass: AIRMASS; or, from ZD, or HA (or ST - RA), DEC and LATITUDE, Allen's
    formula with a scale height of 750. The cards of what it worked out come with it."""
    import math

    import numpy as np

    f32 = np.float32
    radian = f32(57.295779513082320877)
    found: dict[str, float] = {}

    def keep(key: str, value):
        found[key] = float(f"{float(value):.7g}")
        return value

    if "AIRMASS" in header:
        return _angle(header, "AIRMASS"), found
    try:
        zd = _angle(header, "ZD")
    except KeyError:
        try:
            ha = _angle(header, "HA")
        except KeyError:
            st = _angle(header, "ST")
            ha = keep("HA", f32(st - _angle(header, "RA")))
        dec = f32(_angle(header, "DEC") / radian)
        latitude = f32(_angle(header, "LATITUDE") / radian)
        ha = f32(f32(ha / radian) * f32(15))
        coszd = f32(math.sin(latitude) * math.sin(dec)
                    + math.cos(latitude) * math.cos(dec) * math.cos(ha))
        zd = keep("ZD", f32(math.acos(coszd) * float(radian)))
    zd = f32(zd / radian)
    x = f32(750.0 * math.cos(zd))
    root = math.sqrt(f32(f32(f32(x * x) + f32(1500)) + f32(1)))
    return keep("AIRMASS", f32(root - float(x))), found


@register
class Extinction(Task[ExtinctionParams]):
    """IRAF's extinction, from noao/twodspec/longslit/extinction.x. Checked pixel for pixel
    against IRAF 2.18."""

    name = "extinction"
    package = "longslit"
    description = "Correct long-slit frames for atmospheric extinction."
    Params = ExtinctionParams

    def plan(self, params: ExtinctionParams) -> list[Step]:
        return [Step("airmass", "each header's" if params.airmass is None
                     else f"{params.airmass:g}", why=WHY["airmass"]),
                Step("extinct", params.extinction, why=WHY["extinct"]),
                Step("write", params.output)]

    def execute(self, params: ExtinctionParams) -> TaskResult:
        import numpy as np

        from ..core import flux, longslit

        f32 = np.float32
        grid, value = (np.asarray(c, f32) for c in flux.read_extinction(params.extinction))
        ins, given, outs = _lists(params.input, params.output)
        written, warnings, rows, text = [], [], [], []
        for spec, name, output in zip(ins, given, outs, strict=True):
            data, header, var, quality = _real(spec)
            if header.get("EXTCOR") is True or str(header.get("EX-FLAG", "")) == "0":
                text.append(f"Image {name} is extinction corrected.")
                warnings.append(advice.note(
                    f"{name} is extinction corrected already, and was left out",
                    "nothing, unless its EXTCOR or EX-FLAG is wrong; hedit can take it out"))
                continue
            try:
                axis, start, ref, step, log = _dispersion(header, data.shape, params.dispaxis)
            except longslit.LongslitError as error:
                warnings.append(advice.problem(f"No extinction correction for {name}: {error}",
                                               FIX))
                continue
            try:
                airmass, cards = (f32(params.airmass), {}) if params.airmass is not None \
                    else _airmass(header)
            except KeyError as error:
                warnings.append(advice.problem(
                    f"No extinction correction for {name}: no airmass, and no "
                    f"{error.args[0]} to work it out from",
                    "give --airmass, or run setairmass on it"))
                continue
            text.append(f"Extinction correction: {name} -> {output}.")
            pixel = np.arange(1, data.shape[data.ndim - axis] + 1, dtype=f32)
            wave = (start + (pixel - ref) * step).astype(f32)
            if log == 1:
                wave = np.power(10.0, wave.astype(float)).astype(f32)
            curve = np.array([flux.intrp(grid, value, w) for w in wave], f32)
            power = f32(f32(0.4) * airmass) * curve
            factor = np.power(10.0, power.astype(float)).astype(f32)
            beyond = int(((wave < grid[0]) | (wave > grid[-1])).sum())
            if beyond:
                warnings.append(advice.warn(
                    f"{name}: {beyond} of {wave.size} wavelengths lie outside the extinction "
                    f"table ({grid[0]:.0f} to {grid[-1]:.0f}). As in IRAF, the curve's end "
                    "parabola is continued there, which can run away quickly.",
                    "use a table covering the whole spectrum, or trust only the part inside "
                    "it"))
            by = _along(factor, axis, data.ndim)
            header.update(cards)
            header["EXTCOR"] = (True, "extinction corrected")
            header["EX-FLAG"] = (0, "extinction corrected (IRAF's flag)")
            files, notes = _save(
                _target(output), data * by, header,
                None if var is None else var * by.astype(float) ** 2, quality, params,
                f"extinction: {params.extinction} at airmass {float(airmass):.4g}")
            written += files
            warnings += [n for n in notes if n not in warnings]
            rows.append({"image": name, "airmass": round(float(airmass), 5),
                         "first": round(float(factor[0]), 4),
                         "last": round(float(factor[-1]), 4)})
        return TaskResult(outputs=written, steps=self.plan(params),
                          data={"text": text, "values": rows}, warnings=warnings,
                          history=[f"extinction: {len(rows)} image(s)"])


# --------------------------------------------------------------- fluxcalib

class FluxcalibParams(TaskParams):
    input: str = Field(..., description=INPUT, json_schema_extra={"positional": True})
    output: str = Field(..., description=OUTPUT, json_schema_extra={"positional": True})
    fluxfile: str = Field(..., description="The sensitivity spectrum sensfunc wrote.",
                          json_schema_extra={"positional": True})
    fnu: bool = Field(False, description="Flux per hertz (erg/cm2/s/Hz) instead of per "
                                         "Angstrom.")
    exposure: str = Field("", description="The keyword with the exposure time in seconds. "
                                          "Empty: EXPTIME, ITIME or OTIME (IRAF's default).")
    dispaxis: Literal[1, 2] | None = Field(None, description=DISPAXIS)
    uncertainty: Literal["VAR", "ERR", "UNCERT"] = uncertainty_field()
    format: Literal["harwood", "iraf"] = format_field()


def _width(wpc):
    """A pixel's width in wavelength. Of a frame whose wavelengths fall along the axis, IRAF
    takes it as negative, and its flux comes out negative."""
    return abs(wpc)


def _factors(sens, sens_axis, axis_of_image, exptime, fnu: bool):
    """get_fluxdata: what each wavelength of the image is multiplied by; and how many of them
    the sensitivity does not reach."""
    import numpy as np

    from ..core.asi import Interpolant

    f32 = np.float32
    (ff_w0, ff_wpc, ff_log), (w0, wpc, log, nw) = sens_axis, axis_of_image
    factor = np.power(10.0, (f32(-0.4) * sens).astype(float)).astype(f32)
    wave = (w0 + np.arange(nw, dtype=f32) * wpc).astype(f32)
    linear = np.power(10.0, wave.astype(float)) if log == 1 else wave
    outside = 0
    if (w0, wpc, nw, log == 1) != (ff_w0, ff_wpc, sens.size, ff_log == 1):
        if ff_log == 1 and log != 1:
            at = (np.log10(wave.astype(float)) - ff_w0) / ff_wpc + 1
        elif ff_log != 1 and log == 1:
            at = (linear - ff_w0) / ff_wpc + 1
        else:
            at = (wave - ff_w0) / ff_wpc + f32(1)
        at = at.astype(f32)
        outside = int(((at < 0.5) | (at > sens.size + 0.5)).sum())
        curve = Interpolant("spline3", factor)
        factor = np.array([curve(x) for x in at.clip(f32(1), f32(sens.size))], f32)
    dw = np.full(nw, _width(wpc), f32) if log != 1 else \
        (float(f32(2.30259) * _width(wpc)) * linear).astype(f32)
    if fnu:
        w = linear.astype(f32)
        if log == 1:
            dw = (f32(f32(2.30259) * _width(wpc)) * w).astype(f32)
        return (factor / exptime / dw * (w * w) / f32(2.997925e18)).astype(f32), outside
    if log == 1:
        return (factor / exptime / dw).astype(f32), outside
    return (factor * (f32(1) / dw / exptime)).astype(f32), outside


@register
class Fluxcalib(Task[FluxcalibParams]):
    """IRAF's fluxcalib, from noao/twodspec/longslit/fluxcalib.x. Checked pixel for pixel
    against IRAF 2.18."""

    name = "fluxcalib"
    package = "longslit"
    description = "Turn the counts of long-slit frames into flux."
    Params = FluxcalibParams

    def plan(self, params: FluxcalibParams) -> list[Step]:
        return [Step("sensitivity", params.fluxfile, why=WHY["sensitivity"]),
                Step("flux", "erg/cm2/s/Hz" if params.fnu else "erg/cm2/s/A", why=WHY["flux"]),
                Step("write", params.output)]

    def execute(self, params: FluxcalibParams) -> TaskResult:
        import numpy as np

        from ..core import flux, longslit

        f32 = np.float32
        sens, sens_header, _, _ = _real(params.fluxfile)
        sens = sens.reshape(-1, sens.shape[-1])[0]
        try:
            _, start, ref, step, sens_log = _dispersion(
                {**sens_header, "DISPAXIS": 1}, sens.shape, 1)
        except longslit.LongslitError as error:
            advice.fail(f"{params.fluxfile}: {error}",
                        "give the sensitivity spectrum sensfunc wrote, <name>.fits")
        sens_axis = (f32(start + f32(f32(1) - ref) * step), step, sens_log)
        ins, given, outs = _lists(params.input, params.output)
        keys = [params.exposure] if params.exposure else ["EXPTIME", "ITIME", "OTIME"]
        written, warnings, rows, text = [], [], [], []
        for spec, name, output in zip(ins, given, outs, strict=True):
            data, header, var, quality = _real(spec)
            if header.get("FLUXCOR") is True or str(header.get("CA-FLAG", "")) == "0":
                text.append(f"Image {name} is flux calibrated.")
                warnings.append(advice.note(
                    f"{name} is flux calibrated already, and was left out",
                    "nothing, unless its FLUXCOR or CA-FLAG is wrong; hedit can take it out"))
                continue
            try:
                axis, start, ref, step, log = _dispersion(header, data.shape, params.dispaxis)
            except longslit.LongslitError as error:
                warnings.append(advice.problem(f"No flux calibration for {name}: {error}",
                                               FIX))
                continue
            key = next((k for k in keys if k in header), None)
            exptime = 0.0 if key is None else float(_angle(header, key))
            if exptime <= 0:
                warnings.append(advice.problem(
                    f"No flux calibration for {name}: "
                    + (f"no exposure time in {' or '.join(keys)}" if key is None
                       else f"its exposure time, {key}, is {exptime:g}"),
                    "name its keyword with --exposure, or correct it with hedit"))
                continue
            text.append(f"Flux calibration: {name} --> {output}.")
            w0 = f32(start + f32(f32(1) - ref) * step)
            size = data.shape[data.ndim - axis]
            factor, outside = _factors(sens, sens_axis, (w0, step, log, size), f32(exptime),
                                       params.fnu)
            if outside:
                warnings.append(advice.warn(
                    f"{name}: {outside} of {size} wavelengths are beyond the sensitivity "
                    "curve. As in IRAF, they get its value at the nearer end, which is a "
                    "guess.", "trust the flux only where the curve reaches, or observe a "
                              "standard star that covers the rest"))
            if str(header.get("EX-FLAG", "")) != "0" and header.get("EXTCOR") is not True:
                warnings.append(advice.note(
                    f"{name} was not corrected for extinction: its flux is what reached the "
                    "ground, unless sensfunc's curve was made without the extinction too",
                    "run extinction on it first"))
            by = _along(factor, axis, data.ndim)
            header["FLUXCOR"] = (True, "flux calibrated")
            header["CA-FLAG"] = (0, "flux calibrated (IRAF's flag)")
            header["BUNIT"] = flux.FNU_UNIT if params.fnu else flux.FLUX_UNIT
            files, notes = _save(
                _target(output), data * by, header,
                None if var is None else var * by.astype(float) ** 2, quality, params,
                f"fluxcalib: {params.fluxfile}, {exptime:g} s, fnu={params.fnu}")
            written += files
            warnings += [n for n in notes if n not in warnings]
            rows.append({"image": name, "exposure": exptime,
                         "median flux": float(f"{float(np.median(data * by)):.4g}")})
        return TaskResult(outputs=written, steps=self.plan(params),
                          data={"text": text, "values": rows}, warnings=warnings,
                          history=[f"fluxcalib: {len(rows)} image(s)"])


# ------------------------------------------------------------------ fceval

class FcevalParams(TaskParams):
    input: str = Field(..., description="A text file of pixel coordinates, x and y in its "
                                        "first two columns; STDIN reads what is piped in.",
                       json_schema_extra={"positional": True})
    output: str = Field("STDOUT", description="The file to write: x, y and the two fitted "
                                              "coordinates. STDOUT shows them.",
                        json_schema_extra={"positional": True})
    fitnames: str = Field(..., description="Fits in database/fc<name>, comma separated: one "
                                           "for the wavelength, one for the slit, or more "
                                           "of either to average.")
    database: Path = Field(Path("."), description="Reduction directory holding database/.")


def _evaluate(fits: tuple[list, list], points) -> list[tuple[float, float]]:
    """Each point's two coordinates: the average of its axis' fits, or the pixel's own."""
    from ..core import gsurfit

    def mean(these, x, y, own):
        return sum(gsurfit.evaluate(sf, x, y) for sf in these) / len(these) if these else own

    return [(mean(fits[0], x, y, x), mean(fits[1], x, y, y)) for x, y in points]


@register
class Fceval(Task[FcevalParams]):
    """IRAF's fceval, from noao/twodspec/longslit/transform/t_fceval.x. Checked against IRAF
    2.18."""

    name = "fceval"
    package = "longslit"
    description = "Give the wavelength and slit position fitcoords fitted at given pixels."
    Params = FcevalParams

    def plan(self, params: FcevalParams) -> list[Step]:
        return [Step("read", params.fitnames, why=WHY["read"]),
                Step("average", params.input, why=WHY["average"]),
                Step("write", params.output)]

    def execute(self, params: FcevalParams) -> TaskResult:
        import sys

        from ..core import fitcoords as fc
        from ..core import iraffmt
        from ..core import transform as tr

        names = [n.strip() for n in params.fitnames.split(",") if n.strip()]
        try:
            fits_ = [fc.read_fc(Path(params.database) / "database", n) for n in names]
            usf, vsf, _ = tr.surfaces(fits_)
        except (fc.FitcoordsError, tr.TransformError, ValueError) as error:
            advice.fail(str(error), "run fitcoords first: fceval reads database/fc<fitname>")
        if params.input in ("-", "STDIN"):
            lines = sys.stdin.read().splitlines()
        else:
            path = Path(params.input)
            if not path.is_file():
                advice.fail(f"{params.input} not found", "give a text file of x and y",
                            FileNotFoundError)
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        points, skipped = [], 0
        for line in lines:
            pair = [iraffmt.ctod(word) for word in line.split()[:2]]
            if len(pair) == 2 and None not in pair:
                points.append(pair)
            elif line.strip() and not line.lstrip().startswith("#"):
                skipped += 1
        warnings = []
        if skipped:
            warnings.append(advice.note(f"{skipped} lines without two numbers were skipped",
                                        "check the file, if they should have been points"))
        ranges = [(sf.xmin, sf.xmax, sf.ymin, sf.ymax) for sf in usf + vsf]
        off = sum(any(not (a <= x <= b and c <= y <= d) for a, b, c, d in ranges)
                  for x, y in points)
        if off:
            warnings.append(advice.warn(
                f"{off} of {len(points)} points are outside the part of the frame that was "
                "fitted: a polynomial is not to be trusted there",
                "give pixels of the untransformed frame"))
        rows = [(x, y, *found) for (x, y), found in
                zip(points, _evaluate((usf, vsf), points), strict=True)]
        text = [" ".join(f"{v:.16g}" for v in row) for row in rows]
        written = []
        data: dict = {"points": len(rows)}
        if params.output == "STDOUT":
            data = {"text": text, "stdout": "".join(line + "\n" for line in text)}
        else:
            Path(params.output).write_text("".join(line + "\n" for line in text),
                                           encoding="utf-8")
            written = [Path(params.output)]
        return TaskResult(outputs=written, steps=self.plan(params), data=data,
                          warnings=warnings, history=[f"fceval: {len(rows)} points"])
