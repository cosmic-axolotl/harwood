"""imcoords -- image coordinates: IRAF's images.imcoords.

The WCS of an image read and written as IRAF's MWCS does (core.imwcs), and
each task ported from its SPP and held to IRAF 2.18's own output, run
through PyRAF on the same images.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult

PACKAGE = "imcoords"

WHY = {
    "wcsreset": "A section or a resampling leaves its own frame in the header (LTV, "
                "LTM): physical folds it into the world system so the image's pixels "
                "become the physical ones, the sky unchanged; world, or the system's "
                "own name, removes the world system altogether.",
    "wcsedit": "One parameter of a WCS -- CRVAL, CRPIX, CD, LTV, LTM or an axis "
               "attribute -- changed by hand in the frame the image is read in, the "
               "rest of the system left as it was.",
    "mkcwcs": (
        "IRAF's script: a celestial WCS made by hand -- the reference point, the "
        'scale in arcsec per pixel and the position angle -- for an image (or a '
        'new header) that has none, by hedit and wcsedit one parameter at a time.'),
    "wcsctran": (
        "Columns of a text file carried from one of the image's coordinate "
        'systems to another -- logical pixels, the display (tv), physical pixels, '
        "world -- through the image's own WCS, each line written back with those "
        'columns replaced and at least the digits they came with.'),
    "skyctran": (
        'Celestial coordinates carried between sky systems -- FK4, FK5, ICRS, '
        'apparent, ecliptic, galactic, supergalactic, with their equinoxes, '
        "epochs and proper motions -- or between an image's pixels and the sky, "
        "as IRAF's sky library (slalib underneath) does it."),
    "imcctran": (
        "An image's celestial WCS moved to another sky system (FK4 to FK5, "
        'equatorial to galactic, a new equinox): the reference point transformed '
        'and the CD matrix turned by the rotation between the systems, measured '
        'on a grid of points; the pixels are not touched.'),
    "ccmap": (
        'The plate solution: pixel positions matched to catalogue positions, the '
        'sky projected about a reference point into standard coordinates and '
        "geomap's surfaces fitted from the pixels to them; the solution goes to a "
        "database record and, asked, into the image's WCS."),
    "cctran": (
        'Positions carried through a plate solution: pixels to the sky with '
        "forward, the sky to pixels without, by ccmap's record (its distortion "
        'too, with geometry geometric) or by a WCS given by hand.'),
    "ccsetwcs": (
        "A plate solution written into an image's WCS: ccmap's record (with its "
        'distortion as tnx), or a reference point, scales and rotations given by '
        'hand.'),
    "ccstd": (
        'Pixel and sky positions turned into standard coordinates (xi, eta in '
        'arcsec about the tangent point, x and y through the plate solution), or '
        'back, cartesian or polar: what ccmap fits, made visible.'),
    "ccxymatch": (
        "The stars of a pixel list paired with a catalogue's ra and dec -- by the "
        'pattern of their triangles, needing no prior, or within a tolerance '
        'after a known scale and rotation: the input ccmap needs.'),
    "ccfind": (
        "A catalogue's stars located in an image: their ra and dec carried to "
        "pixels by the image's WCS, or by a reference point, scale and rotation, "
        'then centred on the star -- the pixel list ccmap needs, without marking '
        'stars by hand.'),
    "ccget": (
        'The stars of a text catalogue that fall in a field: the records within a '
        'box in ra and dec, written whole or column by column, with the '
        'coordinates in another system when asked.'),
    "hpctran": (
        'A HEALPix map row for a position on the sky, or the position of a row: '
        'nested or ring ordering, at the resolution nside.'),
    "starfind": (
        'Stars found by correlating the image with a gaussian of the given HWHM: '
        'local maxima of that density above threshold, at least sepmin apart, '
        'kept by their area, magnitude, ellipticity and sharpness.'),
}


def _name(given: str) -> str:
    """imgimage: the name without its section."""
    return given.split("[")[0] if "[" in given and given.endswith("]") else given


def _open(spec):
    from ..core import images

    return images.open_hdu(spec, mode="update")


class WcsresetParams(TaskParams):
    image: list[str] = Field(..., description="Images whose WCS is reset.")
    wcs: str = Field(..., description="physical: the logical pixels become the "
                     "physical ones, the world coordinates kept; world, or the name "
                     "of the image's world system: that system removed.")
    verbose: bool = Field(True, description="Say what is done.")


@register
class Wcsreset(Task[WcsresetParams]):
    """IRAF's wcsreset."""

    name = "wcsreset"
    package = PACKAGE
    description = "Reset an image's physical or world coordinate system."
    Params = WcsresetParams

    def plan(self, params: WcsresetParams) -> list[Step]:
        return [Step("wcsreset", f"{params.wcs} on {len(params.image)} image(s)",
                     why=WHY["wcsreset"])]

    def execute(self, params: WcsresetParams) -> TaskResult:
        from ..core import images, imwcs
        from ..core import wcsedit as W

        specs = images.expand(params.image)
        given = (list(params.image) if len(params.image) == len(specs)
                 else [str(s.path) for s in specs])
        lines, warnings, outputs = [], [], []
        for k, spec in enumerate(specs):
            name = _name(given[k])
            if params.verbose:
                lines.append(f"Initializing wcs {params.wcs} for image {name}")
            hdul, hdu = _open(spec)
            try:
                h = hdu.header
                try:
                    mw = imwcs.loadim(h)
                except imwcs.MwcsError:
                    mw = None
                system = mw.wcs.name if mw is not None else ""
                if params.wcs == "physical" and mw is not None:
                    W.reset_physical(mw, h)
                elif params.wcs == "physical":
                    if params.verbose:
                        lines.append(f"\tCannot initialize wcs {params.wcs} for image "
                                     f"{name}")
                    continue
                elif params.wcs in ("world", system):
                    W.clear_wcs(h, int(h.get("NAXIS", 0)))
                else:
                    warnings.append(advice.warn(f"\tCannot find wcs {params.wcs}",
                                                "give physical, world, or the name of "
                                                "the image's world system"))
                    continue
                hdul.flush()
                outputs.append(Path(spec.path))
            finally:
                hdul.close()
        return TaskResult(outputs=outputs, steps=self.plan(params), stdout=lines or None,
                          warnings=warnings)


class WcseditParams(TaskParams):
    image: list[str] = Field(..., description="Images whose WCS is edited; one that "
                             "does not exist is created, header only, with a WCS of "
                             "wcsdim axes.")
    parameter: str = Field(..., description="crval, crpix, cd, ltv, ltm, wtype, axtype, "
                           "units, label or format (unique abbreviations allowed). Not "
                           "read in interactive mode.")
    value: str = Field(..., description="The new value. Not read in interactive mode.")
    axes1: str = Field("", description="Axes to edit, as a range list (1, 1-2, 1,3).")
    axes2: str = Field("", description="For cd and ltm, the second index; empty, the "
                       "diagonal element.")
    wcs: str = Field("world", description="The system edited: world (the image's own), "
                     "physical, or a name; a name the image lacks becomes a new system "
                     "that replaces its WCS, as in IRAF.")
    wcsdim: int = Field(2, ge=1, description="Axes of the WCS of a new image.")
    interactive: bool = Field(False, description="Read commands from the commands file: "
                              "show, a parameter alone to show it, 'parameter value axes1 "
                              "[axes2]' to set it, ? for help, update or quit.")
    commands: Path | None = Field(None, description="The commands for interactive mode, "
                                  "one per line; IRAF reads them from the terminal.")
    verbose: bool = Field(True, description="Print the WCS after the edit.")
    update: bool = Field(True, description="Write the edited WCS into the image.")


@register
class Wcsedit(Task[WcseditParams]):
    """IRAF's wcsedit."""

    name = "wcsedit"
    package = PACKAGE
    description = "Edit an image's world coordinate system."
    Params = WcseditParams

    def plan(self, params: WcseditParams) -> list[Step]:
        what = "commands" if params.interactive else f"{params.parameter} = {params.value}"
        return [Step("wcsedit", f"{what} on {len(params.image)} image(s)",
                     why=WHY["wcsedit"])]

    def execute(self, params: WcseditParams) -> TaskResult:  # noqa: C901
        from importlib import resources

        from ..core import images, imwcs
        from ..core import wcsedit as W
        from .immatch import _header_only

        lines: list[str] = []
        parno, a1, a2 = 0, [], []
        commands: list[str] = []
        helptext = ""
        if params.interactive:
            if params.commands is None:
                advice.fail("interactive mode reads its commands from a file here",
                            "give --commands with one command per line")
            commands = Path(params.commands).read_text(
                encoding="utf-8", errors="replace").splitlines()
            helptext = (resources.files("harwood.data") / "iraf" / "imcoords" /
                        "wcsedit.key").read_text(encoding="utf-8")
        else:
            parno, pname = W.decode_parno(params.parameter)
            if parno <= 0:
                return TaskResult(steps=self.plan(params),
                                  stdout=[f"{pname} is not a legal WCS parameter"])
            ax2 = params.axes2 if parno in (3, 5) else ""
            ok, a1, a2 = W.decode_axlist(parno, params.axes1, ax2)
            if not ok:
                return TaskResult(steps=self.plan(params),
                                  stdout=[W.axes_message(ok, a1, a2, W.IM_MAXDIM)])
        specs = images.expand(params.image)
        given = (list(params.image) if len(params.image) == len(specs)
                 else [str(s.path) for s in specs])
        outputs = []
        for k, spec in enumerate(specs):
            name = _name(given[k])
            path = Path(spec.path)
            created = not path.exists()
            if created:
                _header_only(path)
            hdul, hdu = _open(spec)
            try:
                h = hdu.header
                if created:
                    ndim = params.wcsdim
                    mw = W.mw_open(ndim)
                    W.newsystem(mw, params.wcs, ndim)
                else:
                    mw = imwcs.loadim(h)
                    if not W.ssystem(mw, params.wcs):
                        ndim = int(h.get("NAXIS", 0))
                        mw = W.mw_open(ndim)
                        W.newsystem(mw, params.wcs, ndim)
                    ndim = mw.ndim
                system = mw.wcs.name
                nr, w, ncd, ltm, ltv = W._logical(mw)
                install = False
                if params.interactive:
                    install, out = W.iedit(mw, name, system, ltv, ltm, w, nr, ncd,
                                           commands, params.verbose, helptext)
                    lines += out
                elif params.wcs in ("physical", "world", system):
                    if a1[-1] > ndim:
                        lines.append(f"For image {name} axes1 values must be <= {ndim}")
                    elif (a2[-1] if a2 else 0) > ndim:
                        lines.append(f"For image {name} axes1,2 values must be <= {ndim}")
                    else:
                        W.edit(mw, parno, a1, a2, params.value, ltv, ltm, w, nr, ncd)
                        if params.verbose:
                            lines += W.show(mw, name, system, ltv, ltm, w, nr, ncd)
                        install = params.update
                else:
                    lines.append(f"Cannot find wcs {params.wcs} for image {name}")
                if install:
                    W.install(mw, nr, w, ncd, ltm, ltv, h)
                    hdul.flush()
                    outputs.append(path)
            finally:
                hdul.close()
        return TaskResult(outputs=outputs, steps=self.plan(params), stdout=lines or None)


# ------------------------------------------------------------ mkcwcs, mkcwwcs


def _cl(value: float) -> str:
    """A CL real as a string parameter receives it: %g with 14 digits."""
    from ..core import iraffmt

    return iraffmt.printf(float(value), "g", decpl=14, double=True)


class MkcwcsParams(TaskParams):
    wcsname: str = Field(..., description="The image to receive the WCS; one that does "
                         "not exist is created, header only.")
    wcsref: str = Field("", description="An image whose WCS is copied first (wcscopy).")
    equinox: float | None = Field(None, description="Equinox (years), as EQUINOX; "
                                  "empty, not written.")
    ra: float | None = Field(None, description="RA of the reference point (hours).")
    dec: float | None = Field(None, description="Dec of the reference point (degrees).")
    scale: float | None = Field(None, description="Celestial pixel scale (arcsec/pixel).")
    pa: float | None = Field(0.0, description="Position angle (degrees); empty, 0 with "
                             "the scale in degrees per pixel unconverted, as IRAF has it.")
    lefthanded: bool = Field(True, description="RA increasing to the left (east left, "
                             "north up).")
    projection: Literal["linear", "tan", "sin"] = Field("tan", description="Celestial "
                                                        "projection.")
    rapix: float | None = Field(None, description="RA reference pixel.")
    decpix: float | None = Field(None, description="Dec reference pixel.")


class MkcwwcsParams(MkcwcsParams):
    wave: float | None = Field(None, description="Wavelength of the reference point.")
    wscale: float | None = Field(None, description="Wavelength per pixel.")
    wpix: float | None = Field(None, description="Wavelength reference pixel.")


def _mkc(params, wcsdim: int, ctypes: bool) -> None:
    """mkcwcs.cl and mkcwwcs.cl, call by call."""
    import math

    from ..core import iraffmt
    from ..core.registry import get_task

    name = params.wcsname

    def cl(v):
        """A real as the CL holds what was typed: IRAF's ctod of it."""
        return iraffmt.ctod(repr(float(v)))
    wcsedit = get_task("wcsedit")

    def we(parameter, value, axes1, axes2=""):
        wcsedit.execute(WcseditParams(image=[name], parameter=parameter, value=value,
                                      axes1=axes1, axes2=axes2, wcsdim=wcsdim,
                                      wcs="world", verbose=False, update=True))

    def he(field, value):
        # hedit add+ verify- show- update+, IRAF's: the card and nothing else
        # (harwood's hedit task would add a HISTORY line).
        from astropy.io import fits

        from .imutil import _Edit, _find

        with fits.open(name, mode="update") as hdus:
            h = hdus[0].header
            edit = _Edit(h, name, "", False, False, [], [])
            present = _find(h, field)
            if present is None:
                edit.add(field, value)
            else:
                edit.change(present, value)

    if params.wcsref.strip():
        get_task("wcscopy").execute(get_task("wcscopy").Params(
            images=[name], refimages=[params.wcsref.split()[0]], verbose=False))
    if ctypes and Path(name).exists():
        he("ctype1", "RA---TAN")
        he("ctype2", "DEC---TAN")
    we("axtype", "ra", "1")
    we("axtype", "dec", "2")
    we("wtype", params.projection, "1,2")
    if params.equinox is not None:
        he("equinox", _cl(cl(params.equinox)))
    if params.ra is not None:
        we("crval", _cl(cl(params.ra) * 15), "1")
    if params.dec is not None:
        we("crval", _cl(cl(params.dec)), "2")
    if wcsdim == 3 and params.wave is not None:
        we("crval", _cl(cl(params.wave)), "3")
    if params.scale is not None:
        # The CL reads its constants, and the values typed, with IRAF's ctod,
        # a few units in the last place off the nearest double: near pa=90
        # the cosine shows it.
        pi = iraffmt.ctod("3.14159")
        if params.pa is not None:
            pa = cl(params.pa)
            c = math.cos(pa * pi / 180.0) / 3600.0
            s = math.sin(pa * pi / 180.0) / 3600.0
        else:
            c, s = 1.0, 0.0
        k = cl(params.scale)
        if params.lefthanded:
            cells = (("1", "1", -k * c), ("1", "2", -k * s), ("2", "1", -k * s),
                     ("2", "2", k * c))
        else:
            cells = (("1", "1", k * c), ("1", "2", -k * s), ("2", "1", k * s),
                     ("2", "2", k * c))
        for a1, a2, v in cells:
            we("cd", _cl(v), a1, a2)
    if wcsdim == 3 and params.wscale is not None:
        we("cd", _cl(cl(params.wscale)), "3", "3")
    if params.rapix is not None:
        we("crpix", _cl(cl(params.rapix)), "1")
    if params.decpix is not None:
        we("crpix", _cl(cl(params.decpix)), "2")
    if wcsdim == 3 and params.wpix is not None:
        we("crpix", _cl(cl(params.wpix)), "3")


@register
class Mkcwcs(Task[MkcwcsParams]):
    """IRAF's mkcwcs script."""

    name = "mkcwcs"
    package = PACKAGE
    description = "Make or update a simple celestial world coordinate system."
    Params = MkcwcsParams

    def plan(self, params: MkcwcsParams) -> list[Step]:
        return [Step("mkcwcs", params.wcsname, why=WHY["mkcwcs"])]

    def execute(self, params: MkcwcsParams) -> TaskResult:
        _mkc(params, 2, ctypes=True)
        return TaskResult(outputs=[Path(params.wcsname)], steps=self.plan(params))


@register
class Mkcwwcs(Task[MkcwwcsParams]):
    """IRAF's mkcwwcs script."""

    name = "mkcwwcs"
    package = PACKAGE
    description = "Make or update a celestial and wavelength 3-D world coordinate system."
    Params = MkcwwcsParams

    def plan(self, params: MkcwwcsParams) -> list[Step]:
        return [Step("mkcwwcs", params.wcsname, why=WHY["mkcwcs"])]

    def execute(self, params: MkcwwcsParams) -> TaskResult:
        _mkc(params, 3, ctypes=False)
        return TaskResult(outputs=[Path(params.wcsname)], steps=self.plan(params))


# ---------------------------------------------------------------- wcsctran


class WcsctranParams(TaskParams):
    input: list[str] = Field(..., description="Coordinate files, one for all the images "
                             "or one per image; STDIN reads the standard input.")
    output: list[str] = Field(..., description="Output files, one for all or one per "
                              "image; empty or STDOUT writes to the terminal.")
    image: list[str] = Field(..., description="Images whose WCS is used; a section "
                             "makes logical and tv pixels the section's.")
    inwcs: Literal["logical", "tv", "physical", "world"] = Field(
        "logical", description="System of the input coordinates.")
    outwcs: Literal["logical", "tv", "physical", "world"] = Field(
        "world", description="System of the output coordinates.")
    columns: str = Field("1 2 3 4 5 6 7", description="Columns holding the "
                         "coordinates, in axis order.")
    units: str = Field("", description="Units of world input coordinates per axis: "
                       "hours or native (degrees for celestial axes).")
    formats: str = Field("", description="Output format per axis (e.g. %12.3H); empty, "
                         "the WCS's format attribute for world output, otherwise "
                         "%g with enough digits.")
    min_sigdigits: int = Field(7, description="Least significant digits written.")
    verbose: bool = Field(True, description="Write a comment header per image.")


@register
class Wcsctran(Task[WcsctranParams]):
    """IRAF's wcsctran."""

    name = "wcsctran"
    package = PACKAGE
    description = "Transform coordinate lists using the image WCS."
    Params = WcsctranParams

    def plan(self, params: WcsctranParams) -> list[Step]:
        return [Step("wcsctran", f"{params.inwcs} -> {params.outwcs}",
                     why=WHY["wcsctran"])]

    def execute(self, params: WcsctranParams) -> TaskResult:
        import sys

        from ..core import images, imwcs
        from ..core import wcsctran as W

        imlist = [s for item in params.image for s in images.split_list(item)]
        inlist = [s for item in params.input for s in images.split_list(item)]
        outnames = [s for item in params.output for s in images.split_list(item)] \
            or ["STDOUT"]
        if len(imlist) < 1 or (len(inlist) > 1 and len(inlist) != len(imlist)):
            raise ValueError("Incompatable image and input coordinate list lengths.")
        if len(outnames) > 1 and len(outnames) != len(imlist):
            raise ValueError("Incompatable image and output coordinate list lengths.")
        inwcs = W.WT_WCSSTR.index(params.inwcs) + 1
        outwcs = W.WT_WCSSTR.index(params.outwcs) + 1
        columns = W.columns_list(params.columns)
        units = W.units_list(params.units)

        stdout: list[str] = []
        warnings: list = []
        files: dict[str, list[str]] = {}
        outputs: list[Path] = []
        current: list[str] = stdout
        lines_in: list[str] = []
        in_name = ""
        for k, given in enumerate(imlist):
            spec = images.parse(given)
            header = images.read_header(spec)
            if k < len(inlist):
                in_name = inlist[k]
                if in_name == "STDIN":
                    lines_in = sys.stdin.read().splitlines(keepends=True)
                else:
                    lines_in = Path(in_name).read_text(
                        encoding="utf-8").splitlines(keepends=True)
            if k < len(outnames):
                name = outnames[k]
                if name in ("STDOUT", ""):
                    current = stdout
                else:
                    if Path(name).exists():
                        raise ValueError(f"Cannot open file ({name})")
                    current = files.setdefault(name, [])
                    outputs.append(Path(name))
            out = current
            buf: list[str] = []

            def write(text, buf=buf):
                buf.append(text)

            if params.verbose:
                write(f"\n# Image: {given}  Wcsin: {params.inwcs} Wcsout: {params.outwcs}\n")
            try:
                ndim, wcsndim, ct, axno, fmts = W.prepare(
                    header, f"[{spec.section}]" if spec.section else "", inwcs, outwcs,
                    (params.inwcs, params.outwcs), params.formats)
            except (imwcs.MwcsError, W.ImioError) as e:
                if params.verbose:
                    write(f"# \tWarning: {e}\n")
                ct = None
            if ct is None:
                if params.verbose:
                    write("# \tSkipping: Unable to compile requested transform\n")
            elif ndim != 2 and (inwcs == W.WT_TV or outwcs == W.WT_TV):
                if params.verbose:
                    write("# \tSkipping: Image must be 2D for wcs type tv\n")
            elif len(columns) < ndim or (len(columns) < wcsndim
                                         and inwcs not in (W.WT_LOGICAL, W.WT_TV)):
                if params.verbose:
                    write("# \tSkipping: Too few input coordinate columns\n")
            else:
                if wcsndim > ndim and params.verbose:
                    write("# \tWarning: Image has been dimensionally reduced\n")
                if params.verbose:
                    write("\n")
                W.transform(lines_in, write,
                            lambda t: warnings.append(advice.warn(
                                t.rstrip("\n"),
                                "the line was copied unchanged; check that it has a "
                                "number in every column --columns names")),
                            in_name, columns, units, ndim, inwcs, outwcs, ct, axno, fmts,
                            wcsndim, params.min_sigdigits)
            out.extend(buf)

        for name, chunks in files.items():
            Path(name).write_text("".join(chunks), encoding="utf-8")
        text = "".join(stdout)
        return TaskResult(outputs=outputs, steps=self.plan(params), warnings=warnings,
                          stdout=text.split("\n")[:-1] if text else None)


# ---------------------------------------------------------------- skyctran


class SkyctranParams(TaskParams):
    input: list[str] = Field(..., description="Coordinate files; 'grid' makes a grid of "
                             "points instead; STDIN reads the standard input.")
    output: list[str] = Field(["STDOUT"], description="Output files, one for all or one "
                              "per input; STDOUT writes to the terminal.")
    insystem: str = Field("fk4", description="Input system: fk4, fk5, icrs, apparent, "
                          "ecliptic, galactic, supergalactic (with an equinox and epoch, "
                          "e.g. 'fk4 b1950'), or 'image wcs' (wcs logical, tv, physical "
                          "or world).")
    outsystem: str = Field("fk5", description="Output system, as insystem.")
    transform: bool = Field(False, description="Replace the input columns; no, append the "
                            "new coordinates to the line.")
    lngcolumn: int = Field(1, description="Column of the x/ra/longitude.")
    latcolumn: int = Field(2, description="Column of the y/dec/latitude.")
    plngcolumn: int | None = Field(None, description="Column of the ra proper motion "
                                   "(seconds of time per year).")
    platcolumn: int | None = Field(None, description="Column of the dec proper motion "
                                   "(arcsec per year).")
    pxcolumn: int | None = Field(None, description="Column of the parallax (arcsec).")
    rvcolumn: int | None = Field(None, description="Column of the radial velocity (km/s).")
    ilngmin: float | None = Field(None, description="Grid: least x/ra/longitude; empty, "
                                  "the image's first pixel or the sky's.")
    ilngmax: float | None = Field(None, description="Grid: greatest x/ra/longitude.")
    ilatmin: float | None = Field(None, description="Grid: least y/dec/latitude.")
    ilatmax: float | None = Field(None, description="Grid: greatest y/dec/latitude.")
    nilng: int = Field(10, ge=1, description="Grid points along x/ra/longitude.")
    nilat: int = Field(10, ge=1, description="Grid points along y/dec/latitude.")
    ilngunits: Literal["", "hours", "degrees", "radians"] = Field(
        "", description="Units of the input ra/longitude; empty, the system's own.")
    ilatunits: Literal["", "degrees", "radians"] = Field(
        "", description="Units of the input dec/latitude.")
    ilngformat: str = Field("", description="Grid: format of the input x/ra/longitude.")
    ilatformat: str = Field("", description="Grid: format of the input y/dec/latitude.")
    olngunits: Literal["", "hours", "degrees", "radians"] = Field(
        "", description="Units of the output ra/longitude.")
    olatunits: Literal["", "degrees", "radians"] = Field(
        "", description="Units of the output dec/latitude.")
    olngformat: str = Field("", description="Format of the output x/ra/longitude.")
    olatformat: str = Field("", description="Format of the output y/dec/latitude.")
    verbose: bool = Field(True, description="Print the systems and the files on the "
                          "terminal when the output goes to a file.")


@register
class Skyctran(Task[SkyctranParams]):
    """IRAF's skyctran."""

    name = "skyctran"
    package = PACKAGE
    description = "Transform coordinates from one celestial coordinate system to another."
    Params = SkyctranParams

    def plan(self, params: SkyctranParams) -> list[Step]:
        return [Step("skyctran", f"{params.insystem} -> {params.outsystem}",
                     why=WHY["skyctran"])]

    def execute(self, params: SkyctranParams) -> TaskResult:
        import sys

        from ..core import images
        from ..core import skyctran as S
        from ..core import skywcs as SK

        inlist = [s for item in params.input for s in images.split_list(item)]
        outlist = [s for item in params.output for s in images.split_list(item)]
        if not inlist:
            raise ValueError("The input coordinate file list is empty")
        if not outlist:
            raise ValueError("The output coordinate file list is empty")
        if len(outlist) > 1 and len(outlist) != len(inlist):
            raise ValueError("The number of input and output files are not the same")
        if "imcursor" in inlist:
            raise ValueError("input imcursor reads the image display's cursor, which "
                             "harwood does not drive here; write the positions to a "
                             "file and give that.")
        units = [S.LNG_UNITS.index(params.ilngunits) + 1 if params.ilngunits else 0,
                 S.LAT_UNITS.index(params.ilatunits) + 1 if params.ilatunits else 0,
                 S.LNG_UNITS.index(params.olngunits) + 1 if params.olngunits else 0,
                 S.LAT_UNITS.index(params.olatunits) + 1 if params.olatunits else 0]
        cin = S.decwcs(params.insystem)
        cout = S.decwcs(params.outsystem)
        instat, outstat = cin.stat, cout.stat

        stdout: list[str] = []
        files: dict[str, list[str]] = {}
        warnings: list = []
        outputs: list[Path] = []
        out = stdout
        outname = ""
        first = True
        for k, inname in enumerate(inlist):
            if k < len(outlist):
                outname = outlist[k]
                if outname == "STDOUT":
                    out = stdout
                else:
                    if Path(outname).exists():
                        raise ValueError(f"Cannot open file ({outname})")
                    out = files.setdefault(outname, [])
                    outputs.append(Path(outname))
                out.append("\n")
                if instat == SK.ERR:
                    out.append("# Error decoding the input coordinate system\n")
                out.append(SK.iiwrite("Insystem", params.insystem, cin.mw, cin.coo))
                if outstat == SK.ERR:
                    out.append("# Error decoding the output coordinate system\n")
                out.append(SK.iiwrite("Outsystem", params.outsystem, cout.mw, cout.coo))
            if params.verbose and outname != "STDOUT":
                if first:
                    stdout.append("\n")
                    if instat == SK.ERR:
                        stdout.append("Error decoding the input coordinate system\n")
                    stdout.append(SK.iiwrite("Insystem", params.insystem, cin.mw, cin.coo,
                                             comment=False))
                    if outstat == SK.ERR:
                        stdout.append("Error decoding the output coordinate system\n")
                    stdout.append(SK.iiwrite("Outsystem", params.outsystem, cout.mw,
                                             cout.coo, comment=False))
                    stdout.append("\n")
                stdout.append(f"Input file: {inname}  Output file: {outname}\n")
            out.append(f"\n# Input file: {inname}  Output file: {outname}\n")
            out.append("\n")

            def warn(text):
                warnings.append(advice.warn(
                    text.rstrip("\n"), "the line was copied unchanged; check that the "
                    "columns named hold numbers"))

            if inname == "grid":
                optype = cin.coo.pixtype
                S.grid(out.append, cin, cout,
                       (params.ilngmin, params.ilngmax, params.ilatmin, params.ilatmax),
                       (params.nilng, params.nilat), units,
                       (params.ilngformat, params.ilatformat),
                       (params.olngformat, params.olatformat), params.transform,
                       copy=instat == SK.ERR or outstat == SK.ERR)
                cin.coo.pixtype = optype
            else:
                if inname == "STDIN":
                    lines = sys.stdin.read().splitlines(keepends=True)
                else:
                    lines = Path(inname).read_text(encoding="utf-8").splitlines(keepends=True)
                if instat == SK.ERR or outstat == SK.ERR:
                    S.copytran(lines, out.append, warn, inname, params.lngcolumn,
                               params.latcolumn, params.transform)
                else:
                    S.listran(lines, out.append, warn, inname, cin, cout,
                              (params.lngcolumn, params.latcolumn, params.plngcolumn,
                               params.platcolumn, params.pxcolumn, params.rvcolumn),
                              units, (params.olngformat, params.olatformat), 7,
                              params.transform)
            first = False

        for name, chunks in files.items():
            Path(name).write_text("".join(chunks), encoding="utf-8")
        text = "".join(stdout)
        return TaskResult(outputs=outputs, steps=self.plan(params), warnings=warnings,
                          stdout=text.split("\n")[:-1] if text else None)


# ---------------------------------------------------------------- imcctran


class ImcctranParams(TaskParams):
    image: list[str] = Field(..., description="Images whose celestial WCS is converted.")
    outsystem: str = Field(..., description="The new sky system: fk4, fk5, icrs, "
                           "apparent, ecliptic, galactic, supergalactic, with an equinox "
                           "and epoch (e.g. 'fk5 j2000', 'galactic').")
    nx: int = Field(10, description="Grid points in x for measuring the rotation.")
    ny: int = Field(10, description="Grid points in y.")
    longpole: bool = Field(False, description="Set longpole and latpole instead of "
                           "rotating the CD matrix, where the projection allows either.")
    verbose: bool = Field(True, description="Print the systems and the change.")
    update: bool = Field(True, description="Write the new WCS into the header; no, only "
                         "show the current and the new one.")


@register
class Imcctran(Task[ImcctranParams]):
    """IRAF's imcctran."""

    name = "imcctran"
    package = PACKAGE
    description = "Convert an image's celestial coordinate system to another."
    Params = ImcctranParams

    def plan(self, params: ImcctranParams) -> list[Step]:
        return [Step("imcctran", f"-> {params.outsystem}", why=WHY["imcctran"])]

    def execute(self, params: ImcctranParams) -> TaskResult:
        from ..core import images
        from ..core import imcctran as C

        names = [s for item in params.image for s in images.split_list(item)]
        lines: list[str] = []
        outputs: list[Path] = []
        for given in names:
            name = _name(given)
            spec = images.parse(name)
            if params.update:
                hdul, hdu = _open(spec)
                try:
                    text, more, changed = C.one(name, hdu.header, params.outsystem,
                                                params.nx, params.ny, params.longpole,
                                                params.verbose, True)
                    if changed:
                        hdul.flush()
                        outputs.append(Path(spec.path))
                finally:
                    hdul.close()
            else:
                header = images.read_header(spec)
                text, more, _ = C.one(name, header, params.outsystem, params.nx,
                                      params.ny, params.longpole, params.verbose, False)
            lines.append(text)
            if not more:
                break
        text = "".join(lines)
        return TaskResult(outputs=outputs, steps=self.plan(params),
                          stdout=text.split("\n")[:-1] if text else None)


# ----------------------------------------------------------------------------- ccmap

_LNGUNITS = ["degrees", "radians", "hours"]
_LATUNITS = ["degrees", "radians"]


class CcmapParams(TaskParams):
    input: list[Path] = Field(..., description="The coordinate lists: x, y, ra/longitude "
                              "and dec/latitude in the columns named below.")
    database: Path = Field(..., description="The database file the plate solutions are "
                           "appended to.", json_schema_extra={"positional": True})
    solutions: list[str] = Field(default_factory=list, description="Names of the "
                                 "solutions: one per fit. Empty: the image's name, or the "
                                 "list's.")
    images: list[str] = Field(default_factory=list, description="The images the lists "
                              "belong to, one per list; their WCS is written with "
                              "update.")
    results: list[str] = Field(default_factory=list, description="Results files: one, or "
                               "one per list; STDOUT prints them.")
    xcolumn: int = Field(1, ge=1, description="Column of x.")
    ycolumn: int = Field(2, ge=1, description="Column of y.")
    lngcolumn: int = Field(3, ge=1, description="Column of the ra / longitude.")
    latcolumn: int = Field(4, ge=1, description="Column of the dec / latitude.")
    xmin: float | None = Field(None, description="Lowest x of the surfaces' range. Empty "
                               "is IRAF's INDEF: the list's own. No point is dropped.")
    xmax: float | None = Field(None, description="Highest x of the range.")
    ymin: float | None = Field(None, description="Lowest y of the range.")
    ymax: float | None = Field(None, description="Highest y of the range.")
    lngunits: Literal["", "degrees", "radians", "hours"] = Field(
        "", description="Units of the ra / longitude. Empty: the system's (hours for "
                        "equatorial, degrees otherwise).")
    latunits: Literal["", "degrees", "radians"] = Field("", description="Units of the "
                                                        "dec / latitude.")
    insystem: str = Field("j2000", description="The sky system of the listed positions.")
    refpoint: Literal["coords", "user", "tweak"] = Field(
        "coords", description="coords: the mean of the positions; user: lngref and "
                              "latref (or image keywords); tweak: the image's own tangent "
                              "point moved by the mean offset of the list.")
    xref: list[str] = Field(default_factory=lambda: ["INDEF"], description="Reference x, "
                            "one per list, a number or an image keyword.")
    yref: list[str] = Field(default_factory=lambda: ["INDEF"], description="Reference y.")
    lngref: list[str] = Field(default_factory=lambda: ["INDEF"], description="Reference "
                              "ra / longitude, a number or an image keyword.")
    latref: list[str] = Field(default_factory=lambda: ["INDEF"], description="Reference "
                              "dec / latitude.")
    refsystem: str = Field("INDEF", description="The sky system of the reference point; "
                           "INDEF, the input system's.")
    lngrefunits: Literal["", "degrees", "radians", "hours"] = Field(
        "", description="Units of lngref.")
    latrefunits: Literal["", "degrees", "radians"] = Field("", description="Units of "
                                                           "latref.")
    projection: str = Field("tan", description="The sky projection (tan, sin, arc, car, "
                            "tnx, lin), or a file holding it and its parameters.")
    fitgeometry: Literal["shift", "xyscale", "rotate", "rscale", "rxyscale", "general"] = \
        Field("general", description="What is fitted, as geomap's.")
    function: Literal["chebyshev", "legendre", "polynomial"] = Field(
        "polynomial", description="The surfaces' functions.")
    xxorder: int = Field(2, ge=2, description="Order of the xi fit in x.")
    xyorder: int = Field(2, ge=2, description="Order of the xi fit in y.")
    xxterms: Literal["none", "half", "full"] = Field("half", description="Cross terms of "
                                                     "the xi fit.")
    yxorder: int = Field(2, ge=2, description="Order of the eta fit in x.")
    yyorder: int = Field(2, ge=2, description="Order of the eta fit in y.")
    yxterms: Literal["none", "half", "full"] = Field("half", description="Cross terms of "
                                                     "the eta fit.")
    maxiter: int = Field(0, ge=0, description="Rejection iterations.")
    reject: float | None = Field(3.0, gt=0, description="Rejection limit, in sigma.")
    update: bool = Field(False, description="Write the solution into the images' WCS.")
    pixsystem: Literal["logical", "physical"] = Field("logical", description="The pixel "
                                                      "system of x and y.")
    verbose: bool = Field(True, description="Print the systems and each fit.")


def _list_value(values: list[str], k: int, last: str) -> str:
    """clgfil on a list: the next name, or the last one read once it runs out."""
    items = [w for v in values for w in v.replace(",", " ").split()]
    return items[k] if k < len(items) else (items[-1] if items else last)


def _num(text: str):
    from ..core import iraffmt

    text = text.strip()
    v = iraffmt.ctod(text) if text else None
    return None if v is None or v >= 1.6e308 else v       # INDEF reads as INDEFD


@register
class Ccmap(Task[CcmapParams]):
    """IRAF's ccmap, without its interactive fitting."""

    name = "ccmap"
    package = PACKAGE
    description = "Compute the plate solution of an image from matched pixel and sky " \
                  "positions."
    Params = CcmapParams

    def plan(self, params: CcmapParams) -> list[Step]:
        return [Step("ccmap", f"{len(params.input)} list(s) -> {params.database}",
                     why=WHY["ccmap"])]

    def execute(self, params: CcmapParams) -> TaskResult:  # noqa: C901
        from ..core import ccmap as C
        from ..core import geomap as G
        from ..core import images, mwctran
        from ..core import skywcs as SK
        from ..core.skyctran import decim, decwcs

        files = list(params.input)
        nfiles = len(files)
        if nfiles <= 0:
            advice.fail("Error: The input coordinate file list is empty",
                        "give at least one coordinate list")
        for path in files:
            if not Path(path).exists():
                advice.fail(f"no coordinate list {path}", "check the name")
        recs = [s for item in params.solutions for s in images.split_list(item)]
        if len(recs) > 1 and len(recs) != nfiles:
            advice.fail("Error: List of record names does not match input",
                        "give one solution name per list, or one, or none")
        imnames = [s for item in params.images for s in images.split_list(item)]
        if len(imnames) > 1 and len(imnames) != nfiles:
            advice.fail("Error: Coordinate files and images don't match",
                        "give one image per coordinate list")
        resnames = [s for item in params.results for s in item.replace(",", " ").split()]
        if len(resnames) > 1 and len(resnames) != nfiles:
            advice.fail("Error: List of results files does not match input",
                        "give one results file for all the lists, or one per list")
        insky = decwcs(params.insystem)
        if insky.stat != 0 or insky.mw is not None:
            advice.fail("Error: Cannot decode the input coordinate system",
                        "give a sky system such as j2000, fk4 b1950 or galactic")
        coo = insky.coo
        if params.lngunits:
            coo.nlngunits = _LNGUNITS.index(params.lngunits) + 1
        if params.latunits:
            coo.nlatunits = _LATUNITS.index(params.latunits) + 1
        coo.pixtype = 3 if params.pixsystem == "physical" else 1
        refsystem = "" if params.refsystem.startswith("INDEF") else params.refsystem
        refsky = decwcs(refsystem) if refsystem else None
        refcoo = None
        lngrefunits = _LNGUNITS.index(params.lngrefunits) + 1 if params.lngrefunits else 0
        latrefunits = _LATUNITS.index(params.latrefunits) + 1 if params.latrefunits else 0
        if refsky is None or refsky.stat != 0 or refsky.mw is not None:
            lngrefunits = lngrefunits or coo.nlngunits
            latrefunits = latrefunits or coo.nlatunits
        else:
            refcoo = refsky.coo
            refcoo.nlngunits = lngrefunits = lngrefunits or refcoo.nlngunits
            refcoo.nlatunits = latrefunits = latrefunits or refcoo.nlatunits
        proj_index, projstr = C.projection(params.projection)
        refpoint = C.REFPOINTS.index(params.refpoint) + 1

        out: list[str] = []
        warns: list[str] = []
        res_text: dict[str, str] = {}
        database: list[str] = []
        outputs: list[Path] = []
        opened: list = []
        fits: list[dict] = []
        record_name = ""
        # IRAF closes a results file at the end of its group when there is one
        # per list, else only the one open at the end; a file left open is lost
        kept: set = set()
        last_res = None
        strs = {"xref": "", "yref": "", "lngref": "", "latref": ""}
        k = 0                       # files read so far
        rk = 0                      # results names used
        sk = 0                      # solution names used

        def emit(res, text, comment_text):
            if params.verbose and res != "STDOUT":
                out.append(text)
            if res is not None:
                if res == "STDOUT":
                    out.append(comment_text)
                else:
                    res_text[res] = res_text.get(res, "") + comment_text

        try:
            while k < nfiles:
                group = []          # (path, image name, header, points, refs)
                res = None
                while k < nfiles:
                    path = files[k]
                    name, header = "", None
                    if imnames and k < len(imnames):
                        name = imnames[k]
                        spec = images.parse(_name(name))
                        if params.update:
                            hdul, hdu = _open(spec)
                            opened.append(hdul)
                            header = hdu.header
                        else:
                            header = images.read_header(spec)
                            if int(header.get("NAXIS", 0)) != 2:
                                out.append(f"Skipping file: {path} Image: {name} is not "
                                           "2D\n")
                                k += 1
                                continue
                    if not group:
                        if resnames and rk < len(resnames):
                            res = resnames[rk]
                            rk += 1
                            if res != "STDOUT":
                                res_text[res] = ""
                        if recs:
                            if sk < len(recs):
                                record_name = recs[sk]
                                sk += 1
                        elif header is None:
                            record_name = str(path)
                        else:
                            record_name = name
                    for key in strs:
                        strs[key] = _list_value(getattr(params, key), k, strs[key])
                    dx = _num(strs["xref"])
                    dy = _num(strs["yref"])
                    dlng = _num(strs["lngref"])
                    if dlng is not None and (dlng < 0.0 or dlng > 360.0):
                        dlng = None
                    dlat = _num(strs["latref"])
                    if dlat is not None and (dlat < -90.0 or dlat > 90.0):
                        dlat = None
                    refs = [dx, dy, dlng, dlat]
                    first = not group
                    tcoo, tsys = coo, params.insystem
                    if refpoint == C.CC_COORDS:
                        refs = [None] * 4
                    elif dlng is not None and dlat is not None:
                        tcoo = self._utan(refcoo, coo, refs, lngrefunits, latrefunits)
                        tsys = tcoo.coosystem
                    elif header is not None:
                        tcoo = self._imtan(header, strs, refsystem, refcoo, coo, refs,
                                           lngrefunits, latrefunits)
                        tsys = tcoo.coosystem
                    else:
                        refs = [None] * 4
                    if first:
                        emit(res, SK.iiwrite("Refsystem", tsys, None, tcoo, False),
                             SK.iiwrite("Refsystem", tsys, None, tcoo, True))
                        emit(res, SK.iiwrite("Insystem", params.insystem, None, coo, False),
                             SK.iiwrite("Insystem", params.insystem, None, coo, True))
                    shown = name if header is not None else ""
                    emit(res, f"\nCoords File: {path}  Image: {shown}"
                              f"\n    Database: {params.database}  Solution: {record_name}\n",
                         f"\n# Coords File: {path}  Image: "
                         f"{name if header is not None else ''}\n"
                         f"#     Database: {params.database}  Solution: {record_name}\n")
                    group.append((path, name, header, refs))
                    k += 1
                    if len(recs) > 1 or len(resnames) > 1:
                        break
                if not group:
                    break
                last_res = res
                if res is not None and len(resnames) == nfiles:
                    kept.add(res)               # closed at the end of its group
                self._map(C, G, SK, mwctran, decim, params, group, coo, proj_index,
                          projstr, refpoint, record_name, res, emit, out, warns, database,
                          fits)
        finally:
            for hdul in opened:
                try:
                    if params.update:
                        hdul.flush()
                finally:
                    hdul.close()
        params.database.parent.mkdir(parents=True, exist_ok=True)
        with open(params.database, "a", encoding="utf-8") as f:
            f.write("".join(database))
        outputs.append(params.database)
        if last_res is not None and len(resnames) < nfiles:
            kept.add(last_res)
        for path, text in res_text.items():
            if path not in kept:
                warns.append(advice.warn(
                    f"results file {path} not written: IRAF leaves it open and loses it",
                    "give one results file per list, or one solution name, to keep it"))
                continue
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(text, encoding="utf-8")
            outputs.append(Path(path))
        if params.update:
            outputs += [Path(images.parse(_name(n)).path) for n in imnames]
        steps = self.plan(params)
        if fits:
            steps[0].measured = {"rms": ", ".join(f"{f['xirms']:.4g} {f['etarms']:.4g}"
                                                  for f in fits)}
        text = "".join(out)
        return TaskResult(outputs=outputs, steps=steps, data={"fits": fits},
                          warnings=warns, stdout=text.split("\n")[:-1] if text else None)

    @staticmethod
    def _utan(refcoo, coo, refs, lngrefunits, latrefunits):
        """cc_utan."""
        import dataclasses

        from ..core import skywcs as SK

        if refcoo is not None:
            trefcoo = dataclasses.replace(refcoo)
        else:
            trefcoo = dataclasses.replace(coo)
            trefcoo.nlngunits, trefcoo.nlatunits = lngrefunits, latrefunits
        (refs[2],), (refs[3],) = SK.ultran(trefcoo, coo, [refs[2]], [refs[3]])
        return trefcoo

    @staticmethod
    def _imtan(header, strs, refsystem, refcoo, coo, refs, lngrefunits, latrefunits):
        """cc_imtan: the reference point from the image's keywords."""
        import dataclasses

        from ..core import iraffmt
        from ..core import skywcs as SK

        ix = SK._imgetd(header, strs["xref"])
        iy = SK._imgetd(header, strs["yref"])
        ilng = SK._imgetd(header, strs["lngref"])
        if ilng is not None and (ilng < 0.0 or ilng > 360.0):
            ilng = None
        ilat = SK._imgetd(header, strs["latref"])
        if ilat is not None and (ilat < -90.0 or ilat > 90.0):
            ilat = None
        if ix is not None:
            refs[0] = ix
        if iy is not None:
            refs[1] = iy
        if ilng is None or ilat is None:
            return dataclasses.replace(coo)
        if refcoo is not None:
            tcoo = dataclasses.replace(refcoo)
        else:
            epoch = SK._imgetd(header, refsystem) if refsystem else None
            tcoo = None
            if epoch is not None:
                tcoo = SK.decwstr(f"fk4 b{iraffmt.g(epoch, double=True)}")
                if tcoo.status != 0:
                    tcoo = None
            if tcoo is None:
                tcoo = dataclasses.replace(coo)
            tcoo.nlngunits, tcoo.nlatunits = lngrefunits, latrefunits
        (refs[2],), (refs[3],) = SK.ultran(tcoo, coo, [ilng], [ilat])
        return tcoo

    @staticmethod
    def _map(C, G, SK, mwctran, decim, params, group, coo, proj_index, projstr, refpoint,
             record_name, res, emit, out, warns, database, fits) -> None:
        """cc_map: the group's lists fitted together."""
        import numpy as np

        cols = (params.xcolumn, params.ycolumn, params.lngcolumn, params.latcolumn)
        pts = C.Points()
        counts = []
        for path, name, header, refs in group:
            p = C.read_list(Path(path).read_text(encoding="utf-8", errors="replace"), cols)
            if (refpoint == C.CC_TWEAK and header is not None
                    and None not in refs and p.xref):
                sky = decim(_name(name), header, "", "logical")
                if sky.stat == 0 and sky.mw is not None:
                    shift, refs[2], refs[3] = C.tweak(p, coo, sky, *refs)
                    warns.append(advice.warn(
                        f"Tangent point shift = {shift:.2f}",
                        "this is the offset applied to the tangent point; check it is "
                        "small, as a large one means the image WCS is far off"))
            if not p.xref:
                out.append(f"Coordinate list: {path} has no data in range.\n")
            counts.append(len(p.xref))
            for a in ("xref", "yref", "lngref", "latref"):
                getattr(pts, a).extend(getattr(p, a))
        npts = len(pts.xref)
        if npts == 0:
            out.append("Coordinate lists have no data in range.\n")
            return
        fit = G.Fit(geometry=G.GEOMETRIES.index(params.fitgeometry) + 1,
                    function=params.function, xxorder=params.xxorder,
                    xyorder=params.xyorder, xxterms=params.xxterms,
                    yxorder=params.yxorder, yyorder=params.yyorder,
                    yxterms=params.yxterms, maxiter=params.maxiter,
                    reject=params.reject, real=False, record=record_name,
                    projection=proj_index)
        fit.xoref = _asum(pts.xref) / npts
        fit.yoref = _asum(pts.yref) / npts
        fit.xoin = _asum(pts.lngref) / npts
        fit.yoin = _asum(pts.latref) / npts
        xtan, ytan, ratan, dectan = group[0][3]
        lngmean = latmean = None
        if ratan is None or dectan is None:
            lngmean, latmean = C.refpt(coo, pts.lngref, pts.latref)
            xrefpt = lngmean if ratan is None else ratan
            yrefpt = latmean if dectan is None else dectan
        else:
            xrefpt, yrefpt = ratan, dectan
        w = np.ones(npts)
        if params.xmin is None or params.xmax is None:
            fit.xmin = params.xmin if params.xmin is not None else min(pts.xref)
            fit.xmax = params.xmax if params.xmax is not None else max(pts.xref)
        else:
            fit.xmin, fit.xmax = params.xmin, params.xmax
        if params.ymin is None or params.ymax is None:
            fit.ymin = params.ymin if params.ymin is not None else min(pts.yref)
            fit.ymax = params.ymax if params.ymax is not None else max(pts.yref)
        else:
            fit.ymin, fit.ymax = params.ymin, params.ymax
        nin = len(group)
        listed = group[0][0] if nin == 1 else None

        def failure(err):
            head = (f"Error fitting coordinate list: {listed}\n" if nin == 1
                    else "Error fitting coordinate lists\n")
            emit(res, f"{head}    {err}\n", f"# {head}#     {err}\n")

        xi, eta = [], []
        start = 0
        try:
            for (_path, _im, _header, refs), n in zip(group, counts, strict=True):
                if n == 0:
                    continue
                lngs = pts.lngref[start:start + n]
                lats = pts.latref[start:start + n]
                if refs[2] is None or refs[3] is None:
                    a, b = C.celtostd(projstr, lngs, lats, lngmean, latmean,
                                      coo.nlngunits, coo.nlatunits)
                else:
                    a, b = C.celtostd(projstr, lngs, lats, refs[2], refs[3],
                                      coo.nlngunits, coo.nlatunits)
                xi += a
                eta += b
                start += n
        except mwctran.MwcsError as err:
            failure(err)
            return
        xi = [v * 3600.0 for v in xi]
        eta = [v * 3600.0 for v in eta]
        if xtan is not None and ytan is not None:
            fit.xo, fit.yo = xtan, ytan
            fit.xoref = 0.0
            fit.yoref = 0.0
        emit(res, "Coordinate mapping status\n    ", "# Coordinate mapping status\n#     ")
        xr, yr = np.array(pts.xref), np.array(pts.yref)
        try:
            G.fit_list(fit, xr, yr, np.array(xi), np.array(eta), w)
        except (G.GeomapError, ValueError):
            failure("Too few data points in XI or ETA fits.")
            return
        emit(res, f"{fit.xmsg}  {fit.ymsg}\n", f"{fit.xmsg}  {fit.ymsg}\n")
        xifit, etafit = C.evaluate(fit.sx1, fit.sy1, fit.sx2, fit.sy2, pts.xref, pts.yref)
        lrms = C.rms(fit, xi, eta, xifit, etafit, w)
        lngfit, latfit = C.stdtocel(projstr, [v / 3600.0 for v in xifit],
                                    [v / 3600.0 for v in etafit], xrefpt, yrefpt,
                                    coo.nlngunits, coo.nlatunits)
        line = "Ra/Dec or Long/Lat fit rms: %0.3g  %0.3g   (arcsec  arcsec)\n"
        emit(res, fprintf_("    " + line, *lrms) + C.show(fit, coo, projstr, xrefpt,
                                                          yrefpt, False),
             fprintf_("#     " + line, *lrms) + C.show(fit, coo, projstr, xrefpt, yrefpt,
                                                       True))
        if projstr not in ("tnx", "zpx"):
            a, b = C.evaluate(fit.sx1, fit.sy1, None, None, pts.xref, pts.yref)
            lrms = C.rms(fit, xi, eta, a, b, w)
        wline = "Ra/Dec or Long/Lat wcs rms: %0.3g  %0.3g   (arcsec  arcsec)\n"
        for i, (_path, _im, header, refs) in enumerate(group):
            if header is None:
                continue
            if i == 0:
                emit(res, "Wcs mapping status\n" + fprintf_("    " + wline, *lrms),
                     "# Wcs mapping status\n" + fprintf_("#     " + wline, *lrms))
            if params.update:
                if refs[2] is None or refs[3] is None:
                    C.nwcsim(header, fit.sx1, fit.sy1, fit.sx2, fit.sy2, coo, projstr,
                             lngmean, latmean)
                else:
                    C.nwcsim(header, fit.sx1, fit.sy1, fit.sx2, fit.sy2, coo, projstr,
                             refs[2], refs[3])
                if i == 0:
                    emit(res, "Updating image header wcs\n\n",
                         "# Updating image header wcs\n\n")
        database.append(C.record(fit, coo, proj_index, projstr, xrefpt, yrefpt, lrms))
        if res is not None:
            emit(res, "", C.listing(fit, coo, pts, lngfit, latfit, w))
        fits.append({"record": record_name, "xirms": lrms[0], "etarms": lrms[1],
                     "rejected": len(fit.rejected)})


def _asum(values) -> float:
    total = 0.0
    for v in values:
        total = total + v
    return total


def fprintf_(fmt: str, *args) -> str:
    from ..core.apphot_text import fprintf

    return fprintf(fmt, *args)



# ----------------------------------------------------------------------------- cctran


class CctranParams(TaskParams):
    input: list[str] = Field(..., description="The coordinate files.")
    output: list[str] = Field(default_factory=lambda: ["STDOUT"], description="The "
                              "output files: one, or one per input; STDOUT prints.")
    database: str = Field("", description="ccmap's database. Empty: the WCS comes from "
                          "xref, yref, xmag, ... below.")
    solutions: list[str] = Field(default_factory=list, description="The records: one, "
                                 "or one per input file.")
    geometry: Literal["linear", "geometric"] = Field(
        "geometric", description="linear: the record's linear part only; geometric: "
                                 "with its distortion surfaces.")
    forward: bool = Field(True, description="Pixels to ra/dec; no, ra/dec to pixels.")
    xref: float | None = Field(None, description="Without a database: the reference "
                               "pixel x (INDEF, 0).")
    yref: float | None = Field(None, description="The reference pixel y.")
    xmag: float | None = Field(None, description="x scale, arcsec per pixel (INDEF, 1).")
    ymag: float | None = Field(None, description="y scale, arcsec per pixel.")
    xrotation: float | None = Field(None, description="x axis rotation, degrees.")
    yrotation: float | None = Field(None, description="y axis rotation, degrees.")
    lngref: float | None = Field(None, description="Reference ra / longitude, in "
                                 "lngunits.")
    latref: float | None = Field(None, description="Reference dec / latitude.")
    lngunits: Literal["", "degrees", "radians", "hours"] = Field(
        "", description="Units of the ra / longitude. Empty: the record's (hours).")
    latunits: Literal["", "degrees", "radians"] = Field("", description="Units of the "
                                                        "dec / latitude.")
    projection: str = Field("tan", description="Without a database: the projection, or "
                            "a file holding it.")
    xcolumn: int = Field(1, ge=1, description="Column of x / ra / longitude.")
    ycolumn: int = Field(2, ge=1, description="Column of y / dec / latitude.")
    lngformat: str = Field("", description="Format of the output x / ra / longitude.")
    latformat: str = Field("", description="Format of the output y / dec / latitude.")
    min_sigdigits: int = Field(7, description="Least significant digits written.")


@register
class Cctran(Task[CctranParams]):
    """IRAF's cctran."""

    name = "cctran"
    package = PACKAGE
    description = "Transform coordinates through a plate solution."
    Params = CctranParams

    def plan(self, params: CctranParams) -> list[Step]:
        return [Step("cctran", f"{len(params.input)} file(s)", why=WHY["cctran"])]

    def execute(self, params: CctranParams) -> TaskResult:
        from ..core import ccmap as C
        from ..core import images
        from ..core.skyctran import decwcs

        ins = [s for item in params.input for s in item.replace(",", " ").split()]
        outs = [s for item in params.output for s in item.replace(",", " ").split()]
        if not ins:
            advice.fail("The input file list is empty", "give at least one input file")
        if not outs:
            advice.fail("The output file list is empty", "give an output file or STDOUT")
        if len(outs) > 1 and len(outs) != len(ins):
            advice.fail("Input and output file lists are not the same length",
                        "give one output for all the inputs, or one per input")
        recs = ([s for item in params.solutions for s in images.split_list(item)]
                if params.database else [])
        if params.database and len(recs) > 1 and len(recs) != len(ins):
            advice.fail("Input file and record lists are not the same length.",
                        "give one solution for all the files, or one per file")
        for path in ins:
            if not Path(path).exists():
                advice.fail(f"no coordinate file {path}", "check the name")
        geometry = 1 if params.geometry == "linear" else 3
        lngunits = (["degrees", "radians", "hours"].index(params.lngunits) + 1
                    if params.lngunits else 0)
        latunits = ["degrees", "radians"].index(params.latunits) + 1 if params.latunits else 0

        def init(record):
            if not params.database:
                coo = decwcs("j2000").coo
                coo.nlngunits = lngunits or coo.nlngunits
                coo.nlatunits = latunits or coo.nlatunits
                _, projstr = C.projection(params.projection)

                def d(v, default):
                    return default if v is None else v

                mw = C.mkwcs(coo, projstr, d(params.lngref, 0.0), d(params.latref, 0.0),
                             d(params.xref, 0.0), d(params.yref, 0.0), d(params.xmag, 1.0),
                             d(params.ymag, 1.0), d(params.xrotation, 0.0),
                             d(params.yrotation, 0.0))
                return C.Solution(coo, projstr, mw=mw)
            return C.read_solution(params.database, record, geometry)

        warns: list[str] = []
        texts: dict[str, str] = {}
        printed: list[str] = []
        k = 0
        sol = init(recs[0] if recs else "")
        out = outs[0]
        for n, path in enumerate(ins):
            text = C.transform_text(Path(path).read_text(encoding="utf-8", errors="replace"),
                                    sol, params.forward, params.xcolumn, params.ycolumn,
                                    lngunits, latunits, params.lngformat, params.latformat,
                                    params.min_sigdigits, path,
                                    lambda t: warns.append(advice.warn(
                                        t, "the line was copied unchanged; check its "
                                           "columns --xcolumn --ycolumn")))
            if out == "STDOUT":
                printed.append(text)
            else:
                texts[out] = texts.get(out, "") + text
            if len(outs) > 1 and n + 1 < len(outs):
                out = outs[n + 1]
            if len(recs) > 1:
                k += 1
                if k < len(recs):
                    sol = init(recs[k])
        outputs = []
        for path, text in texts.items():
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(text, encoding="utf-8")
            outputs.append(Path(path))
        for path in outs:
            if path != "STDOUT" and path not in texts:
                Path(path).write_text("", encoding="utf-8")
                outputs.append(Path(path))
        text = "".join(printed)
        return TaskResult(outputs=outputs, steps=self.plan(params), warnings=warns,
                          stdout=text.split("\n")[:-1] if text else None)


# ----------------------------------------------------------------------------- ccsetwcs


class CcsetwcsParams(TaskParams):
    images: list[str] = Field(..., description="The images whose WCS is set.")
    database: str = Field("", description="ccmap's database. Empty: the WCS from xref, "
                          "yref, xmag, ... below.")
    solutions: list[str] = Field(default_factory=list, description="The records: one, "
                                 "or one per image.")
    xref: float | None = Field(None, description="Reference pixel x. Empty: the image's "
                               "centre.")
    yref: float | None = Field(None, description="Reference pixel y.")
    xmag: float | None = Field(None, description="x scale, arcsec per pixel (empty, 1).")
    ymag: float | None = Field(None, description="y scale, arcsec per pixel.")
    xrotation: float | None = Field(None, description="x axis rotation, degrees (empty, "
                                    "0).")
    yrotation: float | None = Field(None, description="y axis rotation, degrees.")
    lngref: float | None = Field(None, description="Reference ra / longitude (empty, 0).")
    latref: float | None = Field(None, description="Reference dec / latitude.")
    lngunits: Literal["", "degrees", "radians", "hours"] = Field(
        "", description="Units of lngref. Empty: the system's.")
    latunits: Literal["", "degrees", "radians"] = Field("", description="Units of "
                                                        "latref.")
    transpose: bool = Field(False, description="Ra / longitude on the image's y axis.")
    projection: str = Field("tan", description="The projection, or a file holding it.")
    coosystem: str = Field("j2000", description="The sky system of the reference point.")
    pixsystem: Literal["logical", "physical"] = Field("logical", description="The pixel "
                                                      "system of xref and yref.")
    update: bool = Field(True, description="Write the WCS; no, only show it.")
    verbose: bool = Field(True, description="Print the WCS.")


@register
class Ccsetwcs(Task[CcsetwcsParams]):
    """IRAF's ccsetwcs."""

    name = "ccsetwcs"
    package = PACKAGE
    description = "Set an image's celestial WCS from a plate solution."
    Params = CcsetwcsParams

    def plan(self, params: CcsetwcsParams) -> list[Step]:
        return [Step("ccsetwcs", f"{len(params.images)} image(s)", why=WHY["ccsetwcs"])]

    def execute(self, params: CcsetwcsParams) -> TaskResult:  # noqa: C901
        from ..core import ccmap as C
        from ..core import geomap as G
        from ..core import images
        from ..core.skyctran import decwcs

        names = [s for item in params.images for s in images.split_list(item)]
        out: list[str] = []
        outputs: list[Path] = []
        coo = projstr = None
        recs: list[str] = []
        if not params.database:
            sky = decwcs(params.coosystem)
            if sky.stat != 0 or sky.mw is not None:
                advice.fail(f"Error decoding the coordinate system {params.coosystem}",
                            "give a sky system such as j2000, b1950 or galactic")
            coo = sky.coo
            if params.lngunits:
                coo.nlngunits = ["degrees", "radians", "hours"].index(params.lngunits) + 1
            if params.latunits:
                coo.nlatunits = ["degrees", "radians"].index(params.latunits) + 1
            _, projstr = C.projection(params.projection)
            coo.pixtype = 3 if params.pixsystem == "physical" else 1
        else:
            recs = [s for item in params.solutions for s in images.split_list(item)]
            if len(recs) > 1 and len(recs) != len(names):
                advice.fail(" The image and record list lengths are different",
                            "give one solution for all the images, or one per image")
        nrec = 0
        for given in names:
            spec = images.parse(_name(given))
            if params.update:
                hdul, hdu = _open(spec)
                header = hdu.header
            else:
                hdul, header = None, images.read_header(spec)
            try:
                if int(header.get("NAXIS", 0)) != 2:
                    out.append(f"Skipping non 2D image {given}\n")
                    continue
                if not params.database:
                    if params.verbose:
                        out.append(f"Image: {given}\n")
                    n1, n2 = int(header.get("NAXIS1", 1)), int(header.get("NAXIS2", 1))

                    def d(v, default):
                        return default if v is None else v

                    vals = (d(params.lngref, 0.0), d(params.latref, 0.0),
                            d(params.xref, (1.0 + n1) / 2.0), d(params.yref, (1.0 + n2) / 2.0),
                            d(params.xmag, 1.0), d(params.ymag, 1.0),
                            d(params.xrotation, 0.0), d(params.yrotation, 0.0))
                    if params.verbose:
                        out.append(C.usershow(coo, projstr, *vals, params.transpose))
                    if params.update:
                        C.userwcs(header, coo, projstr, *vals, params.transpose)
                        hdul.flush()
                        outputs.append(Path(spec.path))
                        if params.verbose:
                            out.append("Updating image header wcs\n")
                    continue
                # imtgetim: one record per 2D image, empty once the list ends
                record = recs[nrec] if nrec < len(recs) else ""
                nrec += 1
                if params.verbose:
                    out.append(f"Image: {given}  Database: {params.database}  "
                               f"Solution: {record}\n")
                sol = C.read_wcs(params.database, record)
                if sol is None:
                    out.append(f"    Cannot find or decode record {record} in database "
                               f"file {params.database}\n")
                    continue
                g = C._geometry(G.Fit(real=False), sol.sx1, sol.sy1)
                proj = sol.projstr
                words = proj.split()
                from ..core import skywcs as SK
                p = SK.strdic(words[0], C.PROJLIST) if words else 0
                if p <= 0 or p == 1:
                    proj = ""
                if params.verbose:
                    out.append(C.usershow(sol.coo, proj, sol.lngref, sol.latref, g["xpix"],
                                          g["ypix"], g["xscale"], g["yscale"], g["xrot"],
                                          g["yrot"], params.transpose))
                if params.update:
                    C.nwcsim(header, sol.sx1, sol.sy1, sol.sx2, sol.sy2, sol.coo, proj,
                             sol.lngref, sol.latref, params.transpose)
                    hdul.flush()
                    outputs.append(Path(spec.path))
                    if params.verbose:
                        out.append("Updating image header wcs\n")
            finally:
                if hdul is not None:
                    hdul.close()
        text = "".join(out)
        return TaskResult(outputs=outputs, steps=self.plan(params),
                          stdout=text.split("\n")[:-1] if text else None)


# ----------------------------------------------------------------------------- ccstd


class CcstdParams(TaskParams):
    input: list[str] = Field(..., description="The coordinate files: x, y, ra, dec on "
                             "each line.")
    output: list[str] = Field(default_factory=lambda: ["STDOUT"], description="The "
                              "output files: one, or one per input; STDOUT prints.")
    database: str = Field("", description="ccmap's database. Empty: the solution from "
                          "xref, yref, xmag, ... below.")
    solutions: list[str] = Field(default_factory=list, description="The records: one, "
                                 "or one per input file.")
    geometry: Literal["linear", "geometric"] = Field(
        "linear", description="linear: the record's linear part only; geometric: with "
                              "its distortion surfaces.")
    forward: bool = Field(True, description="To standard coordinates; no, from them back "
                          "to pixels and the sky.")
    polar: bool = Field(False, description="Standard coordinates as radius and angle.")
    xref: float | None = Field(None, description="Without a database: the reference "
                               "pixel x (empty, 0).")
    yref: float | None = Field(None, description="The reference pixel y.")
    xmag: float | None = Field(None, description="x scale, arcsec per pixel (empty, 1).")
    ymag: float | None = Field(None, description="y scale, arcsec per pixel.")
    xrotation: float | None = Field(None, description="x axis rotation, degrees.")
    yrotation: float | None = Field(None, description="y axis rotation, degrees.")
    lngref: float | None = Field(None, description="Reference ra / longitude, in "
                                 "lngunits.")
    latref: float | None = Field(None, description="Reference dec / latitude.")
    lngunits: Literal["", "degrees", "radians", "hours"] = Field(
        "", description="Units of the ra / longitude. Empty: the record's (hours).")
    latunits: Literal["", "degrees", "radians"] = Field("", description="Units of the "
                                                        "dec / latitude.")
    projection: str = Field("tan", description="Without a database: the projection, or "
                            "a file holding it.")
    xcolumn: int = Field(1, ge=1, description="Column of x / standard x.")
    ycolumn: int = Field(2, ge=1, description="Column of y / standard y.")
    lngcolumn: int = Field(3, ge=1, description="Column of ra / longitude / xi.")
    latcolumn: int = Field(4, ge=1, description="Column of dec / latitude / eta.")
    lngformat: str = Field("", description="Format of the output xi / ra.")
    latformat: str = Field("", description="Format of the output eta / dec.")
    xformat: str = Field("", description="Format of the output x.")
    yformat: str = Field("", description="Format of the output y.")
    min_sigdigits: int = Field(7, description="Least significant digits written.")


@register
class Ccstd(Task[CcstdParams]):
    """IRAF's ccstd."""

    name = "ccstd"
    package = PACKAGE
    description = "Transform pixel and sky coordinates to standard coordinates and back."
    Params = CcstdParams

    def plan(self, params: CcstdParams) -> list[Step]:
        return [Step("ccstd", f"{len(params.input)} file(s)", why=WHY["ccstd"])]

    def execute(self, params: CcstdParams) -> TaskResult:
        from ..core import ccmap as C
        from ..core import images

        ins = [s for item in params.input for s in item.replace(",", " ").split()]
        outs = [s for item in params.output for s in item.replace(",", " ").split()]
        if not ins:
            advice.fail("The input file list is empty", "give at least one input file")
        if not outs:
            advice.fail("The output file list is empty", "give an output file or STDOUT")
        if len(outs) > 1 and len(outs) != len(ins):
            advice.fail("Input and output file lists are not the same length",
                        "give one output for all the inputs, or one per input")
        recs = ([s for item in params.solutions for s in images.split_list(item)]
                if params.database else [])
        if params.database and len(recs) > 1 and len(recs) != len(ins):
            advice.fail("Input file and record lists are not the same length.",
                        "give one solution for all the files, or one per file")
        for path in ins:
            if not Path(path).exists():
                advice.fail(f"no coordinate file {path}", "check the name")
        geometry = 1 if params.geometry == "linear" else 3
        lngunits = (["degrees", "radians", "hours"].index(params.lngunits) + 1
                    if params.lngunits else 0)
        latunits = ["degrees", "radians"].index(params.latunits) + 1 if params.latunits else 0
        p = params

        def init(record):
            if not p.database:
                return C.std_from_parameters(lngunits, latunits, p.projection, p.xref,
                                             p.yref, p.xmag, p.ymag, p.xrotation,
                                             p.yrotation, p.lngref, p.latref)
            return C.std_from_database(p.database, record, geometry)

        warns: list = []
        texts: dict[str, str] = {}
        printed: list[str] = []
        k = 0
        sol = init(recs[0] if recs else "")
        out = outs[0]
        for n, path in enumerate(ins):
            text = C.std_text(Path(path).read_text(encoding="utf-8", errors="replace"),
                              sol, p.forward, p.polar,
                              (p.xcolumn, p.ycolumn, p.lngcolumn, p.latcolumn),
                              lngunits, latunits,
                              (p.xformat, p.yformat, p.lngformat, p.latformat),
                              p.min_sigdigits, path,
                              lambda t: warns.append(advice.warn(
                                  t, "the line was copied unchanged; check its columns "
                                     "--xcolumn --ycolumn --lngcolumn --latcolumn")))
            if out == "STDOUT":
                printed.append(text)
            else:
                texts[out] = texts.get(out, "") + text
            if len(outs) > 1 and n + 1 < len(outs):
                out = outs[n + 1]
            if len(recs) > 1:
                k += 1
                if k < len(recs):
                    sol = init(recs[k])
        outputs = []
        for path, text in texts.items():
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(text, encoding="utf-8")
            outputs.append(Path(path))
        for path in outs:
            if path != "STDOUT" and path not in texts:
                Path(path).write_text("", encoding="utf-8")
                outputs.append(Path(path))
        text = "".join(printed)
        return TaskResult(outputs=outputs, steps=self.plan(params), warnings=warns,
                          stdout=text.split("\n")[:-1] if text else None)


# ----------------------------------------------------------------------------- ccxymatch


class CcxymatchParams(TaskParams):
    input: list[str] = Field(..., description="The pixel lists: x and y.")
    reference: list[str] = Field(..., description="The celestial lists: ra and dec. One, "
                                 "or one per input.")
    output: list[str] = Field(..., description="The matched lists, one per input.")
    tolerance: float = Field(1.0, description="Matching tolerance, arcsec.")
    ptolerance: float = Field(3.0, description="Tolerance of the input triangles, "
                              "pixels.")
    refpoints: str = Field("", description="Tie points: ra dec of up to three stars on "
                           "one line, their x y in the input on the next.")
    xin: float | None = Field(None, description="Input pixel at the reference point "
                              "(empty, 0).")
    yin: float | None = Field(None, description="The y of it.")
    xmag: float | None = Field(None, description="x scale, arcsec per pixel (empty, 1).")
    ymag: float | None = Field(None, description="y scale, arcsec per pixel.")
    xrotation: float | None = Field(None, description="x axis rotation, degrees.")
    yrotation: float | None = Field(None, description="y axis rotation, degrees.")
    projection: str = Field("tan", description="The projection, or a file holding it.")
    lngref: float | None = Field(None, description="Ra / longitude of the tangent point "
                                 "(empty: the list's mean).")
    latref: float | None = Field(None, description="Dec / latitude of the tangent point.")
    lngcolumn: int = Field(1, ge=1, description="Reference column of the ra.")
    latcolumn: int = Field(2, ge=1, description="Reference column of the dec.")
    xcolumn: int = Field(1, ge=1, description="Input column of x.")
    ycolumn: int = Field(2, ge=1, description="Input column of y.")
    lngunits: Literal["degrees", "radians", "hours"] = Field("hours", description="Units "
                                                             "of the ra.")
    latunits: Literal["degrees", "radians"] = Field("degrees", description="Units of the "
                                                    "dec.")
    separation: float = Field(3.0, description="Least separation of the stars, arcsec: "
                              "closer ones are reduced to the first.")
    pseparation: float = Field(9.0, description="Least separation in pixels (read and "
                               "unused, as in IRAF).")
    matching: Literal["tolerance", "triangles"] = Field("triangles", description="The "
                                                        "matching algorithm.")
    nmatch: int = Field(30, description="Most stars of each list in the triangles.")
    ratio: float = Field(10.0, ge=5.0, le=10.0, description="Longest to shortest side of "
                         "the triangles used.")
    nreject: int = Field(10, description="Most rejection passes.")
    lngformat: str = Field("", description="Format of the output ra.")
    latformat: str = Field("", description="Format of the output dec.")
    xformat: str = Field("%13.3f", description="Format of the output x.")
    yformat: str = Field("%13.3f", description="Format of the output y.")
    verbose: bool = Field(True, description="Print the transformations and counts.")


@register
class Ccxymatch(Task[CcxymatchParams]):
    """IRAF's ccxymatch."""

    name = "ccxymatch"
    package = PACKAGE
    description = "Match pixel and celestial coordinate lists."
    Params = CcxymatchParams

    def plan(self, params: CcxymatchParams) -> list[Step]:
        return [Step("ccxymatch", f"{len(params.input)} list(s)", why=WHY["ccxymatch"])]

    def execute(self, params: CcxymatchParams) -> TaskResult:  # noqa: C901
        from ..core import ccmap as C
        from ..core import ccxymatch as M
        from ..core import xyxymatch as X

        p = params
        ins = [s for item in p.input for s in item.replace(",", " ").split()]
        refs = [s for item in p.reference for s in item.replace(",", " ").split()]
        outs = [s for item in p.output for s in item.replace(",", " ").split()]
        if len(refs) > 1 and len(refs) != len(ins):
            advice.fail("The number of input and reference lists are not the same",
                        "give one reference list for all the inputs, or one per input")
        if len(ins) != len(outs):
            advice.fail("The number of input and output lists are not the same",
                        "give one output file per input list")
        for path in [*ins, *refs, *([p.refpoints] if p.refpoints else [])]:
            if not Path(path).exists():
                advice.fail(f"no file {path}", "check the name")
        lngunits = ["degrees", "radians", "hours"].index(p.lngunits) + 1
        latunits = ["degrees", "radians"].index(p.latunits) + 1
        _, projstr = C.projection(p.projection)
        ptol = p.ptolerance if p.matching == "triangles" else p.tolerance
        coeff0 = X.make_coeff(*(0.0 if v is None else v for v in (p.xin, p.yin)),
                              *(1.0 if v is None else v for v in (p.xmag, p.ymag)),
                              *(0.0 if v is None else v for v in (p.xrotation,
                                                                   p.yrotation)))
        lfmt, bfmt = M.default_formats(lngunits, latunits, p.lngformat, p.latformat)
        tie_lines = (iter(Path(p.refpoints).read_text(encoding="utf-8").splitlines())
                     if p.refpoints else None)
        printed: list[str] = []
        outputs: list[Path] = []
        refs_left = iter(refs)
        refname, ref, reftie, state = "", None, [], None
        for inname, outname in zip(ins, outs, strict=True):
            nxt = next(refs_left, None)
            if nxt is not None:
                refname = nxt
                ref = M.read_sky(Path(nxt).read_text(encoding="utf-8", errors="replace"),
                                 p.lngcolumn, p.latcolumn, projstr, p.lngref, p.latref,
                                 lngunits, latunits)
                state = M.ref_state(ref, p.tolerance, p.matching, p.separation,
                                    p.nmatch, p.ratio)
                reftie = (M.ref_ties(next(tie_lines, None), projstr, ref.lngref,
                                     ref.latref, lngunits, latunits)
                          if tie_lines is not None else [])
            assert ref is not None
            intie = (M.in_ties(next(tie_lines, None), len(reftie))
                     if tie_lines is not None else [])
            ntie = min(len(reftie), len(intie))
            ties = [(*reftie[i], *intie[i]) for i in range(ntie)]
            coeff = coeff0
            if ntie > 0:
                solved = X.tie_coeff([t[0] for t in ties], [t[1] for t in ties],
                                     [t[2] for t in ties], [t[3] for t in ties])
                if solved is not None:
                    coeff = solved
            head = f"Input: {inname}  Reference: {refname}  Number of tie points: {ntie}\n"
            out = "\n# " + head + M.ties_text(ties, True) + M.coeff_text(
                "Initial linear transformation", coeff, True)
            if p.verbose:
                printed.append("\n" + head + M.ties_text(ties, False) + M.coeff_text(
                    "Initial linear transformation", coeff, False))
            xin, yin, ilines = X.read_list(inname, p.xcolumn, p.ycolumn)
            m = M.match(ref, state, xin, yin, coeff, p.tolerance, ptol, p.matching,
                        p.separation, p.nmatch, p.ratio, p.nreject)
            if m.message and p.verbose:
                printed.append(m.message + "\n")
            if m.matched is not None:
                if p.verbose:
                    printed.append(M.coeff_text("Matched triangles transformation",
                                                m.matched, False))
                out += M.coeff_text("Matched triangles transformation", m.matched, True)
            if m.columns:
                out += M.COLUMNS + M.pair_lines(m, ref, xin, yin, ilines,
                                                (lfmt, bfmt, p.xformat, p.yformat))
            if p.verbose:
                printed.append(f"{len(m.pairs)} reference coordinates matched\n")
            Path(outname).parent.mkdir(parents=True, exist_ok=True)
            Path(outname).write_text(out, encoding="utf-8")
            outputs.append(Path(outname))
        text = "".join(printed)
        return TaskResult(outputs=outputs, steps=self.plan(params),
                          stdout=text.split("\n")[:-1] if text else None)


# ----------------------------------------------------------------------------- ccfind


class CcfindParams(TaskParams):
    input: list[str] = Field(..., description="The catalogues: ra and dec on each line.")
    output: list[str] = Field(..., description="The located lists, one per input.")
    images: list[str] = Field(..., description="The images, one per input.")
    lngcolumn: int = Field(1, description="Column of the ra / longitude.")
    latcolumn: int = Field(2, description="Column of the dec / latitude.")
    lngunits: Literal["", "degrees", "radians", "hours"] = Field(
        "", description="Units of the ra. Empty: the system's (hours).")
    latunits: Literal["", "degrees", "radians"] = Field("", description="Units of the "
                                                        "dec.")
    insystem: str = Field("j2000", description="The catalogue's sky system.")
    usewcs: bool = Field(False, description="Use the image's own WCS; no, the one from "
                         "xref, xmag, lngref ... below.")
    xref: float | None = Field(None, description="Reference pixel x (empty: the "
                               "centre).")
    yref: float | None = Field(None, description="Reference pixel y.")
    xmag: float | None = Field(None, description="x scale, arcsec per pixel (empty, 1).")
    ymag: float | None = Field(None, description="y scale, arcsec per pixel.")
    xrotation: float | None = Field(None, description="x axis rotation, degrees.")
    yrotation: float | None = Field(None, description="y axis rotation, degrees.")
    lngref: str = Field("INDEF", description="Reference ra: a value, or a header "
                        "keyword holding it.")
    latref: str = Field("INDEF", description="Reference dec: a value or a keyword.")
    lngrefunits: Literal["", "degrees", "radians", "hours"] = Field(
        "", description="Units of lngref.")
    latrefunits: Literal["", "degrees", "radians"] = Field("", description="Units of "
                                                           "latref.")
    refsystem: str = Field("j2000", description="System of the reference point: a "
                           "system, or a keyword holding it.")
    projection: str = Field("tan", description="The projection, or a file holding it.")
    center: bool = Field(True, description="Centre each star.")
    sbox: int = Field(21, ge=11, description="Search box width, pixels.")
    cbox: int = Field(9, ge=5, description="Centring box width, pixels.")
    datamin: float | None = Field(None, description="Least good value.")
    datamax: float | None = Field(None, description="Greatest good value.")
    background: float | None = Field(None, description="Background (empty: the box's "
                                     "mean).")
    maxiter: int = Field(5, ge=2, description="Most centring iterations.")
    tolerance: int = Field(0, ge=0, description="Convergence, pixels.")
    xformat: str = Field("", description="Format of the output x.")
    yformat: str = Field("", description="Format of the output y.")
    verbose: bool = Field(True, description="Print what is done.")


@register
class Ccfind(Task[CcfindParams]):
    """IRAF's ccfind."""

    name = "ccfind"
    package = PACKAGE
    description = "Locate the stars of a celestial catalogue in an image."
    Params = CcfindParams

    def plan(self, params: CcfindParams) -> list[Step]:
        return [Step("ccfind", f"{len(params.input)} catalogue(s)", why=WHY["ccfind"])]

    def execute(self, params: CcfindParams) -> TaskResult:  # noqa: C901
        from ..core import ccfind as F
        from ..core import ccmap as C
        from ..core import images
        from ..core import skyctran as ST
        from ..core import skywcs as SK

        p = params
        ins = [s for item in p.input for s in item.replace(",", " ").split()]
        outs = [s for item in p.output for s in item.replace(",", " ").split()]
        imgs = [s for item in p.images for s in images.split_list(item)]
        if not ins:
            advice.fail("Error: The input coordinate file list is empty",
                        "give at least one catalogue")
        if len(outs) != len(ins):
            advice.fail("Error: The number of input and output files must be the same",
                        "give one output file per catalogue")
        if len(imgs) != len(ins):
            advice.fail("Error: The number of input files and images must be the same",
                        "give one image per catalogue")
        lngunits = (["degrees", "radians", "hours"].index(p.lngunits) + 1
                    if p.lngunits else 0)
        latunits = ["degrees", "radians"].index(p.latunits) + 1 if p.latunits else 0
        lngrefunits = (["degrees", "radians", "hours"].index(p.lngrefunits) + 1
                       if p.lngrefunits else 0)
        latrefunits = (["degrees", "radians"].index(p.latrefunits) + 1
                       if p.latrefunits else 0)
        refsystem = "" if p.refsystem.startswith("INDEF") else p.refsystem
        projstr = C.projection(p.projection)[1] if not p.usewcs else ""
        sbox = p.sbox + 1 if p.sbox % 2 == 0 else p.sbox
        cbox = p.cbox + 1 if p.cbox % 2 == 0 else p.cbox
        cin = ST.decwcs(p.insystem)
        if cin.stat == SK.ERR or cin.mw is not None:
            advice.fail("Error: Cannot decode the input coordinate system",
                        "give a sky system such as j2000, b1950 or galactic")
        if lngunits > 0:
            cin.coo.nlngunits = lngunits
        if latunits > 0:
            cin.coo.nlatunits = latunits
        printed: list[str] = []
        outputs: list[Path] = []
        warns: list = []

        def warn(text):
            warns.append(advice.warn(text, "the star was left out of the output; check "
                                           "its position and the WCS"))

        def refval(header, key, lo, hi):
            """imgetd of the keyword; else the text itself, all of it a number
            within [lo, hi]; else 0."""
            from ..core.xyxymatch import _number

            if key and key in header:
                v = header[key]
                try:
                    return _number(v.strip()) if isinstance(v, str) else float(v)
                except ValueError:
                    pass
            try:
                v = _number(key)
            except ValueError:
                return 0.0
            return v if lo <= v <= hi else 0.0

        for inname, outname, given in zip(ins, outs, imgs, strict=True):
            spec = images.parse(given)
            data, header = images.read(spec)
            hdrfile = str(spec.path)
            to_stdout = outname == "STDOUT"
            out = []
            if data.ndim != 2:
                printed.append(f"Skipping file: {inname} Image: {given} is not 2D\n")
                if not to_stdout:
                    Path(outname).write_text("", encoding="utf-8")
                continue
            verbose = p.verbose and not to_stdout
            if verbose:
                printed.append(f"\nInput File: {inname}  Output File: {outname}\n"
                               f"    Image: {given}  Wcs: \n")
            out.append(f"\n# Input File: {inname}  Output File: {outname}\n"
                       f"#     Image: {given}  Wcs: \n")
            if p.usewcs:
                cout = ST.decim(hdrfile, header, "", given)
                if cout.stat == SK.ERR or cout.mw is None:
                    if verbose:
                        printed.append("Error: Cannot decode the image coordinate system\n")
                    out.append("Error: Cannot decode the image coordinate system\n")
                    text = "".join(out)
                    if to_stdout:
                        printed.append(text)
                    else:
                        Path(outname).write_text(text, encoding="utf-8")
                        outputs.append(Path(outname))
                    continue
            else:
                ny_len, nx_len = data.shape

                def d(v, default):
                    return default if v is None else v

                txref = d(p.xref, (1.0 + nx_len) / 2.0)
                tyref = d(p.yref, (1.0 + ny_len) / 2.0)
                tlng = refval(header, p.lngref, 0.0, 360.0)
                tlat = refval(header, p.latref, -90.0, 90.0)
                sysname = refsystem
                if refsystem and refsystem in header:
                    sysname = str(header[refsystem])
                cout = ST.decwcs(sysname)
                if cout.stat == SK.ERR or cout.mw is not None:
                    cout = ST.decwcs(p.insystem)
                if lngrefunits > 0:
                    cout.coo.nlngunits = lngrefunits
                if latrefunits > 0:
                    cout.coo.nlatunits = latrefunits
                cout.mw = C.mkwcs(cout.coo, projstr, tlng, tlat, txref, tyref,
                                  d(p.xmag, 1.0), d(p.ymag, 1.0), d(p.xrotation, 0.0),
                                  d(p.yrotation, 0.0))
                cout.coo.pixtype = SK.PIXTYPE_LOGICAL
            if verbose:
                printed.append(SK.iiwrite("Insystem", p.insystem, None, cin.coo,
                                          comment=False))
            out.append(SK.iiwrite("Insystem", p.insystem, None, cin.coo))
            mw = cout.mw if p.usewcs else None
            if verbose:
                printed.append(SK.iiwrite("Refsystem", cout.coo.coosystem, mw, cout.coo,
                                          comment=False))
            out.append(SK.iiwrite("Refsystem", cout.coo.coosystem, mw, cout.coo) + "\n")
            text, n = F.listran(Path(inname).read_text(encoding="utf-8", errors="replace"),
                                inname, hdrfile, data.astype("float32"), cin, cout,
                                p.lngcolumn, p.latcolumn, lngunits, latunits,
                                lngrefunits, latrefunits, p.center, sbox // 2, cbox // 2,
                                p.datamin, p.datamax, p.background, p.maxiter,
                                p.tolerance, p.xformat, p.yformat, 7, warn)
            out.append(text)
            if verbose:
                printed.append(f"Located {n} objects in image {given}\n\n")
            if to_stdout:
                printed.append("".join(out))
            else:
                Path(outname).parent.mkdir(parents=True, exist_ok=True)
                Path(outname).write_text("".join(out), encoding="utf-8")
                outputs.append(Path(outname))
        text = "".join(printed)
        return TaskResult(outputs=outputs, steps=self.plan(params), warnings=warns,
                          stdout=text.split("\n")[:-1] if text else None)


# ----------------------------------------------------------------------------- ccget


class CcgetParams(TaskParams):
    input: list[str] = Field(..., description="The catalogue files.")
    output: list[str] = Field(..., description="The output files: one, or one per "
                              "catalogue; STDOUT prints.")
    lngcenter: str = Field("00:00:00.0", description="Ra / longitude of the field "
                           "centre.")
    latcenter: str = Field("00:00:00", description="Dec / latitude of the field centre.")
    lngwidth: float = Field(1.0, ge=0.0, le=360.0, description="Ra / longitude width, "
                            "degrees.")
    latwidth: float = Field(1.0, ge=0.0, le=180.0, description="Dec / latitude width, "
                            "degrees.")
    fcsystem: str = Field("", description="System of the field centre (empty: the "
                          "catalogue's).")
    fclngunits: Literal["", "degrees", "radians", "hours"] = Field(
        "", description="Units of lngcenter.")
    fclatunits: Literal["", "degrees", "radians"] = Field("", description="Units of "
                                                          "latcenter.")
    colaliases: str = Field("", description="Names for the columns, in order (else c1, "
                            "c2, ...).")
    lngcolumn: str = Field("c2", description="The ra column: a number or a name.")
    latcolumn: str = Field("c3", description="The dec column.")
    catsystem: str = Field("j2000", description="The catalogue's sky system.")
    catlngunits: Literal["", "degrees", "radians", "hours"] = Field(
        "", description="Units of the catalogue's ra.")
    catlatunits: Literal["", "degrees", "radians"] = Field("", description="Units of "
                                                           "its dec.")
    outsystem: str = Field("", description="System of the output coordinates (empty: "
                           "the catalogue's).")
    olngunits: Literal["", "degrees", "radians", "hours"] = Field(
        "", description="Units of the output ra.")
    olatunits: Literal["", "degrees", "radians"] = Field("", description="Units of the "
                                                         "output dec.")
    olngformat: str = Field("", description="Format of the output ra.")
    olatformat: str = Field("", description="Format of the output dec.")
    exprs: str = Field("c[*]", description="What is written: c[*], column ranges, names "
                       "or expressions, comma separated.")
    formats: str = Field("", description="Formats of the expressions, comma separated.")
    verbose: bool = Field(True, description="Print what is selected.")


@register
class Ccget(Task[CcgetParams]):
    """IRAF's ccget."""

    name = "ccget"
    package = PACKAGE
    description = "Extract the records of a text catalogue in a field on the sky."
    Params = CcgetParams

    def plan(self, params: CcgetParams) -> list[Step]:
        return [Step("ccget", f"{len(params.input)} catalogue(s)", why=WHY["ccget"])]

    def execute(self, params: CcgetParams) -> TaskResult:  # noqa: C901
        from ..core import ccget as G
        from ..core import iraffmt
        from ..core import skyctran as ST
        from ..core import skywcs as SK

        p = params
        ins = [s for item in p.input for s in item.replace(",", " ").split()]
        outs = [s for item in p.output for s in item.replace(",", " ").split()]
        if not ins:
            advice.fail("Error: The input catalog list is empty", "give a catalogue")
        if not outs:
            advice.fail("Error: The output catalog list is empty", "give an output file")
        if len(outs) > 1 and len(outs) != len(ins):
            advice.fail("Error: The number of input and output catalogs are not the same",
                        "give one output for all, or one per catalogue")

        def center(text, lo, hi):
            v = iraffmt.ctod(text)
            return None if v is None or abs(v) >= 1e307 or not lo <= v <= hi else v
        lngc = center(p.lngcenter, 0.0, 360.0)
        latc = center(p.latcenter, -90.0, 90.0)
        if lngc is None or latc is None:
            advice.fail("Error: Undefined field center", "give lngcenter and latcenter")

        def units(v, lat=False):
            names = ["degrees", "radians"] if lat else ["degrees", "radians", "hours"]
            return names.index(v) + 1 if v else 0

        def nodef(s):
            return "" if s.startswith("INDEF") else s
        fcsystem, catsystem, outsystem = (nodef(p.fcsystem), nodef(p.catsystem),
                                          nodef(p.outsystem))
        fclng, fclat = units(p.fclngunits), units(p.fclatunits, True)
        catlng, catlat = units(p.catlngunits), units(p.catlatunits, True)
        olng, olat = units(p.olngunits), units(p.olatunits, True)
        warns: list = []
        fld = None
        if not (catsystem == fcsystem and fclng == catlng and fclat == catlat):
            s = ST.decwcs(fcsystem)
            fld = s.coo if s.stat != SK.ERR and s.mw is None else None
        s = ST.decwcs(catsystem)
        if s.stat == SK.ERR or s.mw is not None:
            advice.fail("Error: Cannot decode the input coordinate system",
                        "give a sky system such as j2000, b1950 or galactic")
        cat = s.coo
        catlng = catlng if catlng > 0 else cat.nlngunits
        catlat = catlat if catlat > 0 else cat.nlatunits
        cat.nlngunits, cat.nlatunits = catlng, catlat
        if fld is not None:
            fld.nlngunits = fclng if fclng > 0 else fld.nlngunits
            fld.nlatunits = fclat if fclat > 0 else fld.nlatunits
        outc = None
        if not (outsystem == catsystem and olng == catlng and olat == catlat):
            s = ST.decwcs(outsystem)
            if s.stat == SK.ERR or s.mw is not None:
                warns.append(advice.warn("Warning: Cannot decode the output coordinate "
                                         "system", "the catalogue's system is used; give "
                                         "outsystem as j2000, b1950, galactic ..."))
            else:
                outc = s.coo
        lngfmt, latfmt = p.olngformat, p.olatformat
        if outc is not None:
            outc.nlngunits = olng if olng > 0 else outc.nlngunits
            outc.nlatunits = olat if olat > 0 else outc.nlatunits
            dflt = {SK.HOURS: "  %010.1h", SK.DEGREES: "  %9.0h", SK.RADIANS: "  %9.7g"}
            if lngfmt == "" or lngfmt.startswith(" "):
                lngfmt = dflt.get(outc.nlngunits, lngfmt)
            if latfmt == "" or lngfmt.startswith(" "):
                latfmt = dflt.get(outc.nlatunits, latfmt)
        if fld is None:
            tlngc, tlatc = lngc, latc
        else:
            (tlngc,), (tlatc,) = SK.ultran(fld, cat, [lngc], [latc])
        lims = G.limits(cat, tlngc, tlatc, p.lngwidth, p.latwidth)
        cols = G.columns(p.colaliases, p.lngcolumn, p.latcolumn)
        ec = G.expressions(p.exprs, p.formats, lngfmt, latfmt, cols)
        hours = cat.nlngunits == SK.HOURS
        head = (G.fprintf("#\n# Field Center: %10h %9h  Width: %0.4f %0.4f\n" if hours
                          else "#\n# Field Center: %11h %9h  Width: %0.4f %0.4f\n",
                          tlngc, tlatc, p.lngwidth, p.latwidth)
                + G.fprintf("# Field Limits: %9H %9H  %9h %9h\n#\n" if hours
                            else "# Field Limits: %9h %9h  %9h %9h\n#\n", *lims))
        printed: list[str] = []
        texts: dict[str, list[str]] = {}
        outname = outs[0]
        for n, inname in enumerate(ins):
            if n < len(outs):
                outname = outs[n]
            verbose = p.verbose and outname != "STDOUT"
            chunk = []
            if verbose:
                printed.append(f"\nCatalog File: {inname}  Output File: {outname}\n")
            chunk.append(f"\n# Catalog File: {inname}  Output File: {outname}\n")
            fsys, fcoo = (catsystem, cat) if fld is None else (fcsystem, fld)
            osys, ocoo = (catsystem, cat) if outc is None else (outsystem, outc)
            for label, sysname, coo in (("Field System", fsys, fcoo),
                                        ("Catalog System", catsystem, cat),
                                        ("Output System", osys, ocoo)):
                if verbose:
                    printed.append(SK.iiwrite(label, sysname, None, coo, comment=False))
                chunk.append(SK.iiwrite(label, sysname, None, coo))
            if verbose:
                printed.append(head)
            chunk.append(head)
            lines = G.select(Path(inname).read_text(encoding="utf-8", errors="replace"),
                             cols, ec, cat, outc, tlngc, tlatc, p.lngwidth, lims)
            if verbose:
                printed.extend(lines)
            chunk.extend(lines)
            if outname == "STDOUT":
                printed.extend(chunk)
            else:
                texts.setdefault(outname, []).extend(chunk)
        outputs = []
        for name, chunk in texts.items():
            Path(name).parent.mkdir(parents=True, exist_ok=True)
            Path(name).write_text("".join(chunk), encoding="utf-8")
            outputs.append(Path(name))
        text = "".join(printed)
        return TaskResult(outputs=outputs, steps=self.plan(params), warnings=warns,
                          stdout=text.split("\n")[:-1] if text else None)


# ----------------------------------------------------------------------------- hpctran


class HpctranParams(TaskParams):
    row: int | None = Field(None, description="The map row (1-based), for row2ang; set by "
                            "ang2row.")
    lng: float | None = Field(None, description="Longitude, for ang2row; set by row2ang.")
    lat: float | None = Field(None, description="Latitude, for ang2row; set by row2ang.")
    nside: int = Field(512, description="The resolution: 12 nside^2 rows.")
    cunits: Literal["hourdegree", "degrees", "radians"] = Field(
        "degrees", description="Units of lng and lat (hourdegree: lng in hours).")
    maptype: Literal["nest", "ring"] = Field("nest", description="The map's ordering.")
    direction: Literal["ang2row", "row2ang"] = Field("ang2row", description="Which way.")


@register
class Hpctran(Task[HpctranParams]):
    """IRAF's hpctran."""

    name = "hpctran"
    package = PACKAGE
    description = "Convert between HEALPix map rows and sky coordinates."
    Params = HpctranParams

    def plan(self, params: HpctranParams) -> list[Step]:
        return [Step("hpctran", params.direction, why=WHY["hpctran"])]

    def execute(self, params: HpctranParams) -> TaskResult:
        from ..core import healpix as H
        from ..core import iraffmt

        p = params
        nest = p.maptype == "nest"
        try:
            if p.direction == "ang2row":
                if p.lng is None or p.lat is None:
                    advice.fail("ang2row needs lng and lat", "give --lng and --lat")
                lng, lat = p.lng, p.lat
                if p.cunits == "hourdegree":
                    lng = lng * 15.0
                elif p.cunits == "radians":
                    lng, lat = lng * H.RADIAN, lat * H.RADIAN
                row = H.ang2row(lng, lat, nest, p.nside)
                lng, lat = p.lng, p.lat
            else:
                if p.row is None:
                    advice.fail("row2ang needs a row", "give --row")
                row = p.row
                lng, lat = H.row2ang(row, nest, p.nside)
                if p.cunits == "hourdegree":
                    lng = lng / 15.0
                elif p.cunits == "radians":
                    lng, lat = lng / H.RADIAN, lat / H.RADIAN
        except H.HealpixError as e:
            advice.fail(str(e), f"nside goes from 1 to {H.NS_MAX}, a row from 1 to "
                                "12 nside^2, the latitude from -90 to 90")
        line = (f"{row} {iraffmt.printf(lng, 'g', None, double=True)} "
                f"{iraffmt.printf(lat, 'g', None, double=True)}")
        return TaskResult(outputs=[], steps=self.plan(params), stdout=[line],
                          data={"row": row, "lng": lng, "lat": lat})


# ----------------------------------------------------------------------------- starfind


class StarfindParams(TaskParams):
    image: list[str] = Field(..., description="Images to search.")
    output: list[str] = Field(["default"], description="Star lists: default (or a "
                              "directory) is image.obj.N, N the next version.")
    hwhmpsf: float = Field(1.0, description="HWHM of the PSF in pixels.")
    threshold: float = Field(100.0, ge=0.0, description="Detection threshold in ADU.")
    datamin: float | None = Field(None, description="Minimum good data value in ADU.")
    datamax: float | None = Field(None, description="Maximum good data value in ADU.")
    fradius: float = Field(2.5, ge=1.0, description="Fitting radius in HWHM.")
    sepmin: float = Field(5.0, ge=1.0, description="Minimum separation in HWHM.")
    npixmin: int = Field(5, ge=5, description="Minimum number of good pixels above "
                         "background.")
    maglo: float | None = Field(None, description="Lower magnitude limit.")
    maghi: float | None = Field(None, description="Upper magnitude limit.")
    roundlo: float = Field(0.0, ge=0.0, description="Lower ellipticity limit.")
    roundhi: float = Field(0.2, ge=0.0, le=1.0, description="Upper ellipticity limit.")
    sharplo: float = Field(0.5, description="Lower sharpness limit.")
    sharphi: float = Field(2.0, description="Upper sharpness limit.")
    wcs: Literal["", "logical", "physical", "world"] = Field(
        "", description="World coordinate system of the extra columns.")
    wxformat: str = Field("", description="The x axis world coordinate format.")
    wyformat: str = Field("", description="The y axis world coordinate format.")
    boundary: Literal["nearest", "constant", "reflect", "wrap"] = Field(
        "nearest", description="Boundary extension.")
    constant: float = Field(0.0, description="Constant for constant boundary extension.")
    nxblock: int | None = Field(None, description="X size of the working block (all).")
    nyblock: int | None = Field(256, description="Y size of the working block.")
    verbose: bool = Field(False, description="Print the stars as they are found.")


def _sf_outname(image: str, folder: str) -> str:
    """sf_outname / sf_oversion: <folder><root>[<cluster index>].obj.<N>, N one
    more than the highest version there."""
    import re

    m = re.match(r"^([^\[]*)(?:\[(\d+)\])?", image)
    root = m.group(1)
    root = root[max(root.rfind("/"), root.rfind("$")) + 1:]
    stem = f"{root}{m.group(2) if m.group(2) is not None else ''}.obj."
    where = Path(folder) if folder else Path(".")
    version = 0
    for f in where.glob(f"{stem}*") if where.is_dir() else []:
        digits = re.match(r"^\s*[+-]?\d+", f.name[f.name.rfind(".") + 1:])
        if digits:
            version = max(version, int(digits.group(0)))
    return f"{folder}{stem}{version + 1}"


@register
class Starfind(Task[StarfindParams]):
    """IRAF's starfind."""

    name = "starfind"
    package = PACKAGE
    description = "Automatically detect objects in images."
    Params = StarfindParams

    def plan(self, params: StarfindParams) -> list[Step]:
        return [Step("starfind", f"{len(params.image)} image(s), hwhmpsf "
                     f"{params.hwhmpsf}, threshold {params.threshold}", why=WHY["starfind"])]

    def execute(self, params: StarfindParams) -> TaskResult:  # noqa: C901
        import numpy as np

        from ..core import apphot_text as AT
        from ..core import images, imwcs, mwctran
        from ..core import starfind as S

        p = params
        imgs = [s for item in p.image for s in images.split_list(item)]
        outs = [s for item in p.output for s in item.replace(",", " ").split()]
        if len(outs) > 1 and len(outs) != len(imgs):
            advice.fail("Imcompatible image and output list lengths",
                        "give one output per image, or a single default / directory")
        printed: list[str] = []
        outputs: list[Path] = []
        warns: list = []
        fmt = AT.fprintf

        def g(v):
            return "INDEF" if v is None else fmt("%g", v)

        def f3(v):
            return "INDEF" if v is None else fmt("%0.3f", v)

        if not outs:
            advice.fail("the output list is empty", "give default, a directory or a name")
        for oi, given in enumerate(imgs):
            spec = images.parse(given)
            data, header = images.read(spec)
            data = np.asarray(data, dtype=np.float32)
            while data.ndim > 2 and data.shape[0] == 1:
                data = data[0]
            if data.ndim == 1:
                data = data[np.newaxis, :]
            hdrfile = str(spec.path)
            # t_starfind: a name ending in a directory, or whose file part starts
            # with "default", or past the end of the list, is the default name
            # in that directory.
            o = outs[min(oi, len(outs) - 1)]
            folder = o[:max(o.rfind("/"), o.rfind("$")) + 1]
            if o[len(folder):].startswith("default") or folder == o or oi >= len(outs):
                outname = _sf_outname(given, folder)
            else:
                outname = o
            # The coordinate transformation and the world formats.
            ct = None
            mw = None
            if p.wcs:
                try:
                    mw = imwcs.loadim(header)
                    ct = mwctran.sctran(mw, "logical", p.wcs, [1, 2])
                except (imwcs.MwcsError, ValueError) as e:
                    warns.append(advice.warn(f"Warning: {e}", "the world columns are left "
                                             "out; check the image's WCS"))
                    ct = mw = None

            def wfmt(given_fmt, axis, ct=ct, mw=mw):
                if ct is None or given_fmt:
                    return given_fmt
                got = mw.wcs.gwattrs(axis, "format") if mw is not None else None
                if got:
                    return got
                return "%11.8g" if p.wcs == "world" else "%9.3f"

            twx, twy = wfmt(p.wxformat, 1), wfmt(p.wyformat, 2)
            # Without a transformation the two world formats are empty strings.
            fmtstr = "   " + " ".join(["%9.3f", "%9.3f", twx, twy, "%7.2f", "%6d", "%6.2f",
                                       "%6.3f", "%6.1f", "%7.3f", "%6d"]) + "\n"
            out: list[str] = []
            if p.verbose:
                printed.append(
                    f"\nImage: {hdrfile}  Output: {outname}\nDetection Parameters\n"
                    f"    Hwhmpsf: {f3(p.hwhmpsf)} (pixels)  Threshold: {g(p.threshold)} "
                    f"(ADU) Npixmin: {p.npixmin}\n"
                    f"    Datamin: {g(p.datamin)} (ADU)  Datamax: {g(p.datamax)} (ADU)\n"
                    f"    Fradius: {f3(p.fradius)} (HWHM)  Sepmin: {f3(p.sepmin)} (HWHM)\n\n")
            out.append(
                f"\n# Image: {hdrfile}  Output: {outname}\n# Detection Parameters\n"
                f"#     Hwhmpsf: {f3(p.hwhmpsf)} (pixels)  Threshold: {g(p.threshold)} (ADU)"
                f"  Npixmin: {p.npixmin}\n"
                f"#     Datamin: {g(p.datamin)} (ADU)  Datamax: {g(p.datamax)} (ADU)\n"
                f"#     Fradius: {g(p.fradius)} (HWHM)  Sepmin: {g(p.sepmin)} (HWHM)\n"
                f"# Selection Parameters\n"
                f"#     Maglo: {f3(p.maglo)}  Maghi: {f3(p.maghi)}\n"
                f"#     Roundlo: {f3(p.roundlo)} Roundhi: {f3(p.roundhi)}\n"
                f"#     Sharplo: {f3(p.sharplo)}  Sharphi: {f3(p.sharphi)}\n"
                f"# Columns\n#     1: X      2: Y \n")
            if ct is None:
                out.append("#     3: Mag    4: Area\n#     5: Hwhm   6: Roundness\n"
                           "#     7: Pa     8: Sharpness\n\n")
            else:
                out.append("#     3: Wx     4: Wy \n#     5: Mag    6: Area\n"
                           "#     7: Hwhm   8: Roundness\n#     9: Pa    10: Sharpness\n\n")

            def star(line, out=out):
                out.append(line)
                if p.verbose:
                    printed.append(line)

            S.find(data, p.hwhmpsf, p.threshold, p.datamin, p.datamax, p.fradius, p.sepmin,
                   p.npixmin, p.maglo, p.maghi, p.roundlo, p.roundhi, p.sharplo, p.sharphi,
                   p.boundary, p.constant, p.nxblock, p.nyblock, fmtstr, ct, star)
            if p.verbose:
                printed.append(
                    f"\nSelection Parameters\n    Maglo: {f3(p.maglo)}  Maghi: {f3(p.maghi)}\n"
                    f"    Roundlo: {f3(p.roundlo)}  Roundhi: {f3(p.roundhi)}\n"
                    f"    Sharplo: {f3(p.sharplo)}  Sharphi: {f3(p.sharphi)}\n")
            Path(outname).write_text("".join(out), encoding="utf-8")
            outputs.append(Path(outname))
        stdout = "".join(printed).splitlines() if printed else []
        return TaskResult(outputs=outputs, steps=self.plan(params), stdout=stdout,
                          warnings=warns)
