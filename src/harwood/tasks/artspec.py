"""artdata's spectra: mk1dspec, mk2dspec and mkechelle, the headers for them (mkheader), and
the ready-made examples (mkexamples)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult
from .artdata import (
    _cards,
    _comment,
    _comment_value,
    _start,
    _yesno,
    shipped,
)

WHY = {
    "known": "A spectrum whose lines and continuum are known is how to find out what a "
    "reduction does to them.",
    "header": "Some tasks need keywords an image has not got: an artificial one, or one from "
    "a telescope that did not write them.",
}
STANDARD = "artdata$stdheader.dat"
#: What says how the pixels are stored, which no other header can say.
_STRUCTURE = ("SIMPLE", "XTENSION", "BITPIX", "NAXIS", "EXTEND", "PCOUNT", "GCOUNT", "TFIELDS",
              "BSCALE", "BZERO", "BLANK", "EXTNAME", "EXTVER", "INHERIT", "CHECKSUM",
              "DATASUM", "END")
_COMMENTARY = ("COMMENT", "HISTORY", "")


def _structural(key: str) -> bool:
    return key in _STRUCTURE or (key.startswith("NAXIS") and key[5:].isdigit())


def _targets(inputs, output):
    if output and len(output) != len(inputs):
        advice.fail(
            "Output image list does not match input image list",
            "give one output for each input, or none to change the input",
        )
    return list(output) or list(inputs)


def _names(items) -> list[str]:
    from ..core import images

    return [str(word) for item in items for word in images.split_list(item)]


def _nth(files: list[str], k: int) -> str:
    """imtgetim: the k-th file, or the last when there are fewer."""
    return files[min(k, len(files) - 1)].strip() if files else ""


def _open(name: str):
    """An image's spec, its pixels in single precision and its header."""
    import numpy as np

    from ..core import images

    spec = images.parse(name)
    if not spec.path.exists():
        advice.fail(f"Cannot open image ({name})", "check the name")
    data, header = images.read(spec)
    if data is None or data.dtype.names or data.ndim > 2:
        advice.fail(f"{name} is not an image of spectra",
                    "give an image of one or two dimensions, as mk1dspec makes them")
    return spec, np.asarray(data, np.float32), header


def _save(data, header, name, target, new, spec, task):
    from astropy.io import fits

    from ..core import images, provenance
    from .artdata import _store

    return _store(data, header, name, target, new, spec, task, provenance, fits, images)


def _double(value: float) -> str:
    """%g of a real parameter in double, as clgetd gives it."""
    from ..core import iraffmt

    return iraffmt.g(float(value), double=True)


# ---------------------------------------------------------------- mkheader


class MkHeaderParams(TaskParams):
    images: list[str] = Field(
        ..., description="Images whose header is to change.",
        json_schema_extra={"positional": True},
    )
    headers: list[str] = Field(
        ..., description="Images, or files of FITS cards, one for each; the last is used "
                         "again for the images that are left.",
    )
    append: bool = Field(
        True, description="Add to the header there is; with --no-append it is replaced, "
                          "coordinates and all."
    )


@register
class MkHeader(Task[MkHeaderParams]):
    """IRAF's mkheader: the keywords of an image, or of a file of FITS cards, added to the
    header of others or put in its place."""

    name = "mkheader"
    package = "artdata"
    description = "Add to or replace the header of images."
    Params = MkHeaderParams

    def plan(self, params: MkHeaderParams) -> list[Step]:
        return [Step("append" if params.append else "replace",
                     f"the header of {', '.join(params.images)}, from "
                     f"{', '.join(params.headers)}", why=WHY["header"])]

    def execute(self, params: MkHeaderParams) -> TaskResult:
        from ..core import images, provenance

        files = _names(params.headers)
        if not files:
            advice.fail("No header files specified", "give an image or a file of FITS cards")
        written, steps, warnings = [], [], []
        for k, spec in enumerate(images.expand(params.images)):
            source = _nth(files, k)
            cards = [c for c in _cards(source).cards if not _structural(c.keyword)]
            if not spec.path.exists():
                advice.fail(f"Cannot open image ({spec})", "check the name")
            hdul, hdu = images.open_hdu(spec, "update")
            with hdul:
                kept = self._change(hdu.header, cards, params.append)
                how = "appended" if params.append else "substituted"
                provenance.stamp_header(hdu.header, [f"mkheader: {source} {how}"])
            if kept:
                warnings.append(advice.warn(
                    f"{spec}: already there, and kept: {', '.join(dict.fromkeys(kept))}",
                    "change them with hedit, or put the new header in the place of the old "
                    "with --no-append"))
            step = Step("append" if params.append else "replace", f"{spec} from {source}",
                        why=WHY["header"])
            step.measured = {"cards": len(cards) - len(kept)}
            steps.append(step)
            written.append(spec.path)
        return TaskResult(outputs=written, steps=steps, warnings=warnings,
                          data={"images": len(written)})

    @staticmethod
    def _change(header, cards, append: bool) -> list[str]:
        """The cards into the header; the keywords it had, whose values stay."""
        if not append:
            for key in [k for k in header if not _structural(k)]:
                header.remove(key, ignore_missing=True)
        kept = []
        for card in cards:
            if card.keyword in _COMMENTARY or card.keyword not in header:
                header.append(card, end=True)
            else:
                kept.append(card.keyword)
        return kept


# ---------------------------------------------------------------- mk1dspec


class MkOneSpecParams(TaskParams):
    input: list[str] = Field(
        ..., description="Spectra to create or to add to.",
        json_schema_extra={"positional": True},
    )
    output: list[str] = Field(
        default_factory=list, description="Images to write, when not changing the input."
    )
    ap: int = Field(1, ge=1, description="The line of the image the spectrum goes to.")
    rv: float = Field(0.0, description="The radial velocity in km/s, or the redshift.")
    z: bool = Field(False, description="--rv is a redshift.")
    title: str = Field("", description="The title of a new image.")
    ncols: int = Field(512, ge=1, description="Pixels of a new spectrum.")
    naps: int = Field(1, ge=1, description="Spectra in a new image, a line each.")
    header: str = Field(
        STANDARD, description="An image, or a file of FITS cards, for a new image's header."
    )
    wstart: float = Field(
        4000.0, description="The first wavelength, in Angstroms, of a spectrum that has none."
    )
    wend: float = Field(8000.0, description="The last wavelength of a spectrum with none.")
    continuum: float = Field(1000.0, description="The continuum at the first pixel.")
    slope: float = Field(0.0, description="What it rises by a pixel.")
    temperature: float = Field(
        5700.0, ge=0, description="The black body the continuum follows, in Kelvin; 0 for "
                                  "none."
    )
    fnu: bool = Field(False, description="The black body per unit of frequency, not of "
                                         "wavelength.")
    lines: list[str] = Field(
        default_factory=list,
        description="Files of lines: wavelength, peak, profile and widths. One that is not "
                    "there gets the random ones written to it.",
    )
    nlines: int = Field(0, ge=0, description="How many random lines, if no file has them.")
    profile: Literal["gaussian", "lorentzian", "voigt"] = Field(
        "gaussian", description="The profile of a line whose file does not say."
    )
    peak: float = Field(
        -0.5, description="The highest random peak, over the continuum; below 0 it absorbs."
    )
    gfwhm: float = Field(20.0, gt=0, description="The gaussian width at half maximum, in "
                                                 "Angstroms.")
    lfwhm: float = Field(20.0, ge=0, description="The lorentzian width at half maximum.")
    seed: int = Field(1, description="The seed of the random numbers.")
    nxsub: int = Field(10, ge=1, description="Points computed in each pixel, for the lines.")
    dynrange: float = Field(100000.0, gt=1, description="How far out a profile goes: its "
                                                        "peak over where it is cut.")
    comments: bool = Field(True, description="Put these parameters in the header.")


@register
class MkOneSpec(Task[MkOneSpecParams]):
    """IRAF's mk1dspec: a spectrum with a continuum, sloped or of a black body, and lines
    from a list or at random; or the same added to a spectrum that exists. For a seed the
    pixels are IRAF's."""

    name = "mk1dspec"
    package = "artdata"
    description = "Make artificial one-dimensional spectra."
    Params = MkOneSpecParams

    def plan(self, params: MkOneSpecParams) -> list[Step]:
        lines = ", ".join(params.lines) or (f"{params.nlines} random" if params.nlines
                                            else "none")
        return [Step("write", f"{', '.join(params.output or params.input)} (lines: {lines})",
                     why=WHY["known"])]

    def execute(self, params: MkOneSpecParams) -> TaskResult:
        inputs = _names(params.input)
        targets = _targets(inputs, params.output)
        files = _names(params.lines)
        written, warnings, count = [], [], 0
        for k, name in enumerate(inputs):
            path, n = self._one(name, targets[k], _nth(files, k), params, warnings)
            written.append(path)
            count += n
        return TaskResult(outputs=written, steps=self.plan(params), warnings=warnings,
                          data={"images": len(written), "lines": count})

    def _one(self, name, target, listing, params, warnings):
        from dataclasses import replace

        import numpy as np

        from ..core import artspec, artwcs, images

        spec = images.parse(name)
        new = name == target and not spec.path.exists()
        scale = (1.0, 0.0)
        smw = None
        if new:
            shape = (params.naps, params.ncols) if params.naps > 1 else (params.ncols,)
            data = np.zeros(shape, np.float32)
            header = _cards(params.header)
            header.remove("OBJECT", ignore_missing=True)
            if params.title:
                header["OBJECT"] = params.title
            rows = artwcs.new(params.ncols, params.naps)
        else:
            spec, data, header = _open(name)
            smw, rows = artwcs.read(header, data.shape[::-1])
            scale = artwcs.lterm(smw)
            if len(rows) != (data.shape[0] if data.ndim > 1 else 1):
                advice.fail(f"{name} is a frame, with its dispersion down the columns",
                            "mk2dspec puts spectra into frames")
        nlines, ncols = data.shape if data.ndim > 1 else (1, data.size)
        line = min(params.ap, nlines)
        if line != params.ap:
            warnings.append(advice.warn(f"{name} has {nlines} spectra: the last was used",
                                        "give a line that is there with --ap"))
        row = rows[line - 1]
        fresh = row.dtype < 0
        if fresh:
            nw = min(params.ncols, ncols)
            if nw < 2:
                advice.fail("A spectrum of one pixel has no dispersion", "raise --ncols")
            row = replace(row, dtype=0, w1=params.wstart, nw=nw, z=0.0, coeff="",
                          dw=(params.wend - params.wstart) / (nw - 1))
            if row.dw == 0:
                advice.fail("The first and last wavelengths are the same",
                            "change --wstart or --wend")
            rows[line - 1] = row
        elif row.dtype > 0:
            warnings.append(advice.warn(
                f"{name}: its dispersion is not linear, and the lines are put as if it were",
                "make it linear with dispcor first"))
        z = artspec.redshift(params.rv, params.z)
        lines, listed = self._lines(listing, row, z, params)
        whole = data if data.ndim > 1 else data[None, :]
        values = whole[line - 1].astype(float)
        artspec.spectrum(values, min(row.nw, ncols), row.w1, row.dw, z, lines,
                         params.continuum, params.slope, params.temperature, params.fnu,
                         params.nxsub, params.dynrange)
        whole[line - 1] = values.astype(np.float32)
        if params.comments:
            self._comments(header, listed, len(lines), params)
        if fresh:
            if smw is None or smw.format != artwcs.shdr.ND:
                artwcs.write(header, rows, ncols, data.ndim, lterm=scale)
            else:       # a frame's one dispersion is for all its lines
                artwcs.write(header, [replace(r, dtype=0, w1=row.w1, dw=row.dw, nw=row.nw,
                                              low=None, high=None) for r in rows],
                             ncols, data.ndim, lterm=scale)
        return _save(data, header, name, target, new, spec, "mk1dspec"), len(lines)

    def _lines(self, listing, row, z, params):
        """The lines from the file, or random ones, written to it if it has a name."""
        from ..core import artdata, artspec

        state, _ = artdata.new_state(params.seed)
        default = artspec.PROFILES[params.profile]
        path = Path(shipped(listing)) if listing else None
        if path is not None and path.exists():
            return self._read(path, z, default, state, params), listing
        lines = artspec.random_lines(params.nlines, row.w1, row.dw, row.nw, z, default,
                                     params.peak, params.gfwhm, params.lfwhm, state)
        if path is not None:
            if not len(lines):
                advice.fail(f"Cannot open file ({listing})",
                            "check the name, or ask for random lines with --nlines")
            names = {v: k for k, v in artspec.PROFILES.items()}
            with path.open("w", encoding="utf-8") as out:
                for kind, w, p, a, b in zip(lines.kinds, lines.waves, lines.peaks,
                                            lines.gauss, lines.lorentz, strict=True):
                    widths = [a, b] if kind == artspec.VOIGT else \
                        [b] if kind == artspec.LORENTZ else [a]
                    out.write(f"{_double(w / z)} {_double(p * z)} {names[kind]:>10} "
                              + " ".join(_double(v / z) for v in widths) + "\n")
        return lines, listing

    def _read(self, path, z, default, state, params):
        from ..core import artdata, artspec, iraffmt

        out = artspec.Lines()
        for text in path.read_text(encoding="utf-8", errors="replace").splitlines():
            words = text.split()
            scan: list = []
            for k, word in enumerate(words[:5]):
                value = word if k == 2 else iraffmt.ctod(word)
                if value is None:
                    break
                scan.append(value)
            if not scan:
                continue
            kind = default
            if len(scan) > 2:
                found = [v for k, v in artspec.PROFILES.items()
                         if k.startswith(scan[2].lower())]
                kind = found[0] if found else default
            peak = scan[1] if len(scan) > 1 \
                else params.peak * float(artdata.urand(state))
            gfwhm, lfwhm = params.gfwhm, params.lfwhm
            if len(scan) == 5:
                gfwhm, lfwhm = scan[3], scan[4]
            elif len(scan) == 4 and kind == artspec.LORENTZ:
                lfwhm = scan[3]
            elif len(scan) == 4:
                gfwhm = scan[3]
            out.add(kind, z * scan[0], peak / z, z * gfwhm, z * lfwhm)
        return out

    def _comments(self, header, listed, count, params):
        from ..core import iraffmt

        _comment(header, f"# {iraffmt.cnvtime()}")
        _comment(header, "begin    mk1dspec")
        _comment_value(header, "ap", str(params.ap))
        _comment_value(header, "rv", _double(params.rv))
        _comment_value(header, "z", _yesno(params.z))
        for key in ("wstart", "wend", "continuum", "slope", "temperature"):
            _comment_value(header, key, _double(getattr(params, key)))
        _comment_value(header, "fnu", _yesno(params.fnu))
        if count:
            if listed:
                _comment_value(header, "lines", listed)
            _comment_value(header, "nlines", str(count))
            if not listed:
                _comment_value(header, "profile", params.profile)
                for key in ("peak", "gfwhm", "lfwhm"):
                    _comment_value(header, key, _double(getattr(params, key)))
                _comment_value(header, "seed", str(params.seed))


# ---------------------------------------------------------------- mk2dspec


class MkTwoSpecParams(TaskParams):
    input: list[str] = Field(
        ..., description="Frames to create or to add to.",
        json_schema_extra={"positional": True},
    )
    models: list[str] = Field(
        ..., description="A file for each frame, a spectrum a line: its image, scale, "
                         "profile (gaussian or slit), width, change of width a line, "
                         "position at the middle line, change of position a line.",
    )
    output: list[str] = Field(
        default_factory=list, description="Images to write, when not changing the input."
    )
    title: str = Field("", description="The title of a new image.")
    ncols: int = Field(100, ge=1, description="Columns of a new image.")
    nlines: int = Field(512, ge=1, description="Lines of a new image, along the dispersion.")
    header: str = Field(
        STANDARD, description="An image, or a file of FITS cards, for a new image's header."
    )
    comments: bool = Field(True, description="Put these parameters in the header.")


@register
class MkTwoSpec(Task[MkTwoSpecParams]):
    """IRAF's mk2dspec: one-dimensional spectra spread over a frame, as a slit or fibres put
    them on a detector, the dispersion down the columns. The pixels are IRAF's."""

    name = "mk2dspec"
    #: A folder the caller will delete, left out of what the header says of the models.
    scratch = ""
    package = "artdata"
    description = "Make artificial frames from one-dimensional spectra."
    Params = MkTwoSpecParams

    def plan(self, params: MkTwoSpecParams) -> list[Step]:
        return [Step("write", f"{', '.join(params.output or params.input)} from "
                              f"{', '.join(params.models)}", why=WHY["known"])]

    def execute(self, params: MkTwoSpecParams) -> TaskResult:
        import numpy as np

        from ..core import artspec, images

        inputs = _names(params.input)
        targets = _targets(inputs, params.output)
        files = _names(params.models)
        written, count, warnings = [], 0, []
        for k, (name, target) in enumerate(zip(inputs, targets, strict=True)):
            listing = _nth(files, k)
            if not listing or not Path(listing).is_file():
                advice.fail(f"Can't access model file ({listing})", "check the name")
            spec = images.parse(name)
            new = name == target and not spec.path.exists()
            if new:
                data = np.zeros((params.nlines, params.ncols), np.float32)
                header = _cards(params.header)
                header.remove("OBJECT", ignore_missing=True)
                if params.title:
                    header["OBJECT"] = params.title
                header["DISPAXIS"] = 2
            else:
                spec, data, header = _open(name)
                if data.ndim != 2:
                    advice.fail(f"{name} is not a frame", "give one of two dimensions")
            models = self._models(listing, warnings)
            artspec.expand(data, models)
            if params.comments:
                _start(header, "mk2dspec")
                _comment_value(header, "models",
                               listing.replace(self.scratch or "\0", ""))
                for line in Path(listing).read_text(encoding="utf-8",
                                                    errors="replace").splitlines():
                    line = line.replace("\t", " ").replace(self.scratch or "\0", "")
                    _comment(header, line[:70])
            written.append(_save(data, header, name, target, new, spec, "mk2dspec"))
            count += len(models)
        return TaskResult(outputs=written, steps=self.plan(params), warnings=warnings,
                          data={"images": len(written), "spectra": count})

    def _models(self, listing, warnings):
        import numpy as np

        from ..core import artspec, iraffmt

        out = []
        for line in Path(listing).read_text(encoding="utf-8", errors="replace").splitlines():
            words = line.split()
            if len(words) < 7:
                continue
            scale, *numbers = (iraffmt.ctod(w) for w in (words[1], *words[3:7]))
            if scale is None or None in numbers:
                continue
            kind = [k for k in ("gaussian", "slit") if k.startswith(words[2].lower())]
            if not kind:
                advice.fail(f"{listing}: no profile is called {words[2]}",
                            "use gaussian or slit")
            if numbers[0] <= 0:
                advice.fail(f"{listing}: a spectrum {words[3]} pixels wide",
                            "give a width above 0")
            _, data, _ = _open(words[0])
            if data.ndim > 1:
                if data.shape[0] > 1:
                    warnings.append(advice.warn(
                        f"{words[0]} has {data.shape[0]} spectra: the first was used",
                        "name another with a section: [*,2]"))
                data = data[0]
            out.append(artspec.Model((data * np.float32(scale)).astype(np.float32), kind[0],
                                     *numbers))
        if not out:
            advice.fail("No model spectra defined",
                        "a line has seven words: image, scale, profile, width, change of "
                        "width, position, change of position")
        return out


# ---------------------------------------------------------------- mkechelle


class MkEchelleParams(TaskParams):
    images: list[str] = Field(
        ..., description="Images to create, or to add to with --clobber.",
        json_schema_extra={"positional": True},
    )
    clobber: bool = Field(False, description="Add to the images that exist.")
    ncols: int = Field(512, ge=1, description="Columns of a new image, across the dispersion.")
    nlines: int = Field(512, ge=2, description="Lines of a new image, along the dispersion.")
    norders: int = Field(23, ge=1, description="How many orders.")
    title: str = Field("Artificial Echelle Spectrum", description="The title of a new image.")
    header: str = Field(
        STANDARD, description="An image, or a file of FITS cards, for a new image's header."
    )
    listing: bool = Field(False, description="Print what the gratings come to.")
    make: bool = Field(True, description="Make the images.")
    comments: bool = Field(True, description="Put these parameters in the header.")
    xc: float | None = Field(
        None, description="The column of the blaze peak, from 0; by default the middle."
    )
    yc: float | None = Field(
        None, description="The line of the blaze peak, from 0; by default the middle."
    )
    pixsize: float | None = Field(
        0.027, description="The size of a pixel, in mm; none if the lengths are in pixels."
    )
    profile: Literal["extracted", "gaussian", "slit"] = Field(
        "gaussian", description="The orders across the dispersion; extracted makes a "
                                "spectrum a line."
    )
    width: float = Field(5.0, gt=0, description="The width of an order at half maximum.")
    scattered: float = Field(0.0, ge=0, description="The peak of the scattered light.")
    f: float | None = Field(590.0, description="The echelle's focal length, mm or pixels.")
    gmm: float | None = Field(31.6, description="Its grooves a mm.")
    blaze: float | None = Field(63.0, description="Its blaze angle, in degrees.")
    theta: float | None = Field(
        69.0, description="Its angle of incidence; above 360, the angle to the blaze and 360."
    )
    order: int | None = Field(112, description="The order the others are counted from.")
    wavelength: float | None = Field(
        5007.49, description="The wavelength at that order's blaze, in Angstroms."
    )
    dispersion: float | None = Field(
        2.61, description="The dispersion there, in Angstroms a mm, or a pixel."
    )
    cf: float | None = Field(590.0, description="The crossdisperser's focal length.")
    cgmm: float | None = Field(226.0, description="Its grooves a mm.")
    cblaze: float | None = Field(4.53, description="Its blaze angle.")
    ctheta: float | None = Field(-11.97, description="Its angle of incidence.")
    corder: int | None = Field(1, ge=0, description="Its order; 0 is a prism.")
    cwavelength: float | None = Field(6700.0, description="Its blaze wavelength.")
    cdispersion: float | None = Field(70.0, description="The dispersion there.")
    rv: float = Field(0.0, description="The radial velocity in km/s, or the redshift.")
    z: bool = Field(False, description="--rv is a redshift.")
    continuum: float = Field(1000.0, description="The continuum at the reference blaze.")
    temperature: float = Field(
        5700.0, ge=0, description="The black body the continuum follows, in Kelvin; 0 for "
                                  "none."
    )
    lines: list[str] = Field(
        default_factory=list,
        description="Files of lines: wavelength, peak and sigma. One that is not there gets "
                    "the random ones written to it.",
    )
    nrandom: int = Field(0, ge=0, description="How many random lines, if no file has them.")
    peak: float = Field(
        -0.5, description="The highest random peak, over the continuum; below 0 it absorbs."
    )
    sigma: float = Field(1.0, gt=0, description="The sigma of the lines, in Angstroms.")
    seed: int = Field(1, description="The seed of the random numbers.")
    nxsub: int = Field(10, ge=1, description="Points computed in each pixel, for the lines.")
    dynrange: float = Field(100000.0, gt=1, description="How far out a line goes: its peak "
                                                        "over where it is cut.")


@register
class MkEchelle(Task[MkEchelleParams]):
    """IRAF's mkechelle: the spectrum an echelle and its crossdisperser put on a detector,
    or its orders extracted, from the gratings' parameters: the blaze, the overlap of the
    orders and their curvature come from them. For a seed the pixels are IRAF's."""

    name = "mkechelle"
    package = "artdata"
    description = "Make artificial echelle spectra."
    Params = MkEchelleParams

    def plan(self, params: MkEchelleParams) -> list[Step]:
        return [Step("write" if params.make else "list",
                     f"{', '.join(params.images)} ({params.norders} orders, {params.profile})",
                     why=WHY["known"])]

    def execute(self, params: MkEchelleParams) -> TaskResult:
        from ..core import artdata, artspec

        warnings = []
        gratings = []
        for what, echelle, values in (
                ("Echelle grating", True,
                 (params.f, params.gmm, params.blaze, params.theta, params.order,
                  params.wavelength, params.dispersion)),
                ("Crossdisperser grating", False,
                 (params.cf, params.cgmm, params.cblaze, params.ctheta, params.corder,
                  params.cwavelength, params.cdispersion))):
            if echelle and params.order == 0:
                advice.fail("Order 0 of an echelle is not a spectrum", "give --order")
            try:
                grating = artspec.resolve(artspec.Grating(*values), params.pixsize, echelle)
            except artspec.GratingError as error:
                advice.fail(f"{what}: {error.args[0]}",
                            "give at least five of its seven parameters, or the order, the "
                            "wavelength and the dispersion")
            if grating.trouble:
                warnings.append(advice.warn(
                    f"{what}: {grating.trouble}; its dispersion was taken as linear",
                    "give at least five of its seven parameters for a real one"))
            gratings.append(grating)
        listed = artspec.listed(*gratings, params.pixsize) if params.listing else None
        written, count, steps = [], 0, []
        if params.make:
            files = _names(params.lines)
            # one generator for all the images, as in IRAF
            state, _ = artdata.new_state(params.seed)
            for k, name in enumerate(_names(params.images)):
                path, n, orders = self._one(name, _nth(files, k), gratings, state, params)
                written.append(path)
                count += n
                step = Step("write", name, why=WHY["known"])
                step.measured = {"orders": f"{orders[0]}-{orders[1]}", "lines": n}
                steps.append(step)
        return TaskResult(outputs=written, steps=steps or self.plan(params),
                          warnings=warnings, stdout=listed,
                          data={"images": len(written), "lines": count})

    def _one(self, name, listing, gratings, state, params):
        import numpy as np

        from ..core import artspec, images

        spec = images.parse(name)
        new = not spec.path.exists()
        extracted = params.profile == "extracted"
        nc, nl, norders = params.ncols, params.nlines, params.norders
        if new:
            data = np.zeros((norders, nl) if extracted else (nl, nc), np.float32)
            header = _cards(params.header)
            header.remove("OBJECT", ignore_missing=True)
            if params.title:
                header["OBJECT"] = params.title
        else:
            if not params.clobber:
                advice.fail(f"Image already exists ({name})",
                            "add the spectrum to it with --clobber, or give another name")
            spec, data, header = _open(name)
            if data.ndim != 2:
                advice.fail(f"{name} is not an image of two dimensions",
                            "give a frame, or extracted orders with --profile extracted")
            if extracted:
                norders, nl = data.shape
            else:
                nl, nc = data.shape
        made = artspec.Echelle(*gratings, nc, nl, norders, params.xc, params.yc, extracted)
        if new and extracted:
            self._coordinates(header, made, params)
        elif new:
            header["DISPAXIS"] = 2
        z = artspec.redshift(params.rv, params.z, single=True)
        lines = self._lines(listing, made, z, state, params)
        spectra = made.spectra(lines, params.continuum, params.temperature, params.nxsub,
                               params.dynrange)
        if extracted:
            data = (data + spectra).astype(np.float32)
        else:
            made.paint(data, spectra, params.profile, params.width, params.scattered)
        if params.comments:
            self._comments(header, made, listing, len(lines), params)
        path = _save(data, header, name, name, new, spec, "mkechelle")
        return path, len(lines), (made.first, made.last)

    def _coordinates(self, header, made, params):
        import numpy as np

        from ..core import artwcs

        real = np.float32
        linear = made.echelle.linear
        central = real(real(made.echelle.order) * made.w0)
        rows = []
        for i, m in enumerate(range(made.first, made.last + 1), 1):
            x = made.column(real(central / real(m)))
            w1, dw = (real(made.mw1 / real(m)), real(made.k[2] / real(m))) if linear \
                else (1.0, 1.0)
            rows.append(artwcs.Row(
                i, m, 0 if linear else -1, float(w1), float(dw), made.nl, 0.0,
                float(real(real(real(1) + x) - real(params.width))),
                float(real(real(real(1) + x) + real(params.width)))))
        artwcs.write(header, rows, made.nl, 2, labelled=linear)

    def _lines(self, listing, made, z, state, params):
        import numpy as np

        from ..core import artdata, iraffmt

        real = np.float32
        path = Path(shipped(listing)) if listing else None
        if path is None or not path.exists():
            lines = made.random_lines(params.nrandom, z, params.peak, params.sigma, state)
            if path is not None:
                if not lines:
                    advice.fail(f"Cannot open file ({listing})",
                                "check the name, or ask for random lines with --nrandom")
                path.write_text("".join(
                    f"{iraffmt.g(float(real(w / z)))} {iraffmt.g(float(real(p * z)))} "
                    f"{iraffmt.g(float(real(s / z)))}\n" for w, p, s in lines),
                    encoding="utf-8")
            return lines
        out = []
        for text in path.read_text(encoding="utf-8", errors="replace").splitlines():
            scan = []
            for word in text.split()[:3]:
                value = iraffmt.ctod(word)
                if value is None:
                    break
                scan.append(real(value))
            if not scan:
                continue
            sigma = scan[2] if len(scan) > 2 else real(params.sigma)
            peak = scan[1] if len(scan) > 1 else \
                real(real(params.peak) * artdata.urand(state))
            if sigma <= 0:
                advice.fail(f"{listing}: a line of sigma {text.split()[2]}",
                            "give a sigma above 0, in Angstroms")
            out.append((real(scan[0] * z), real(peak / z), real(sigma * z)))
        return out

    def _comments(self, header, made, listing, count, params):
        import numpy as np

        from ..core import iraffmt

        real = np.float32

        def put(key, value):
            if value is None:
                value = "INDEF"
            elif not isinstance(value, str | int):
                value = iraffmt.g(float(real(value)))
            _comment_value(header, key, str(value))

        def mm(value, times):
            if value is None or params.pixsize is None:
                return value
            size = real(params.pixsize)
            return real(real(value) * size) if times else real(real(value) / size)

        _start(header, "mkechelle")
        put("profile", params.profile)
        if params.profile != "extracted":
            put("width", params.width)
            put("scattered", params.scattered)
        put("norders", params.norders)
        put("xc", real(real(1) + made.xc))
        put("yc", real(real(1) + made.yc))
        put("pixsize", params.pixsize)
        for start, g in (("", made.echelle), ("c", made.cross)):
            prism = g.order == 0
            put(f"{start}f", None if g.linear else mm(g.f, True))
            put(f"{start}gmm", g.gmm)
            put(f"{start}blaze", g.blaze)
            put(f"{start}theta", g.theta)
            put(f"{start}order", int(g.order))
            put(f"{start}wavelength", g.wavelength)
            put(f"{start}dispersion", g.dispersion if prism else mm(g.dispersion, False))
        put("rv", params.rv)
        put("z", _yesno(params.z))
        put("continuum", params.continuum)
        put("temperature", params.temperature)
        if count:
            if listing:
                put("lines", listing)
            put("nlines", count)
            put("peak", params.peak)
            put("sigma", params.sigma)
            put("seed", params.seed)


# --------------------------------------------------------------- mkexamples


EXAMPLES = {
    "galcluster": "A cluster of galaxies, with the field's and stars.",
    "galfield": "A field of galaxies and stars.",
    "globular": "A globular cluster.",
    "starfield": "A field of stars.",
    "henear": "Helium, neon and argon arcs, not calibrated.",
    "henear1d": "One helium, neon and argon arc, not calibrated.",
    "heneardc": "Helium, neon and argon arcs, calibrated in wavelength.",
    "spectrum": "Spectra of a star, calibrated in wavelength.",
    "ecarc": "An echelle's thorium arc, extracted, not calibrated.",
    "ecarcdc": "An echelle's thorium arc, extracted and calibrated.",
    "ecarc2d": "An echelle's thorium arc, the whole frame.",
    "echelle": "An echelle's spectrum of a star, extracted and calibrated.",
    "ecobj2d": "An echelle's spectrum of a star, the whole frame.",
    "longslit": "A long slit frame: --oseed 2 a hot continuum, 3 the sky, 4 a flat field, "
                "5 an arc, 6 a galaxy, any other a star.",
    "lsarc": "A long slit arc.",
    "lsobj": "A long slit star over the sky.",
    "lsgal": "A long slit galaxy over the sky.",
    "multifiber": "Nine fibres, each brighter than the one before.",
}
_ARC, _OBJECT = "mkexamples$archdr.dat", "mkexamples$objhdr.dat"
_LINEAR = {"gmm": None, "blaze": None, "theta": None}


class MkExamplesParams(TaskParams):
    name: Literal[tuple(EXAMPLES)] = Field(  # type: ignore[valid-type]
        ..., description="Which: a field (galcluster, galfield, globular, starfield), spectra "
                         "(henear, henear1d, heneardc, spectrum), an echelle (ecarc, "
                         "ecarcdc, ecarc2d, echelle, ecobj2d), or a frame of spectra "
                         "(longslit, lsarc, lsobj, lsgal, multifiber).",
        json_schema_extra={"positional": True},
    )
    image: str = Field(
        ..., description="The image to make.", json_schema_extra={"positional": True}
    )
    oseed: int = Field(
        1, description="The seed of the objects; for henear, heneardc and spectrum, how "
                       "many spectra, and for longslit, which frame."
    )
    nseed: int = Field(1, description="The seed of the noise.")
    comments: bool = Field(False, description="Put every parameter in the header.")


@register
class MkExamples(Task[MkExamplesParams]):
    """IRAF's mkexamples: images ready to try a task on, each made by the others of this
    package with fixed parameters. With the same seeds they are IRAF's images."""

    name = "mkexamples"
    package = "artdata"
    description = "Make example images: star and galaxy fields, spectra, frames."
    Params = MkExamplesParams

    def plan(self, params: MkExamplesParams) -> list[Step]:
        return [Step("write", f"{params.image}: {EXAMPLES[params.name]}", why=WHY["known"])]

    def execute(self, params: MkExamplesParams) -> TaskResult:
        import tempfile

        from ..core import images

        path = images.parse(params.image).path
        if path.exists():
            advice.fail(f"Image {params.image} already exists", "give another name")
        with tempfile.TemporaryDirectory(prefix="hrwd_art_") as folder:
            _Example(params, str(path), Path(folder)).make()
        return TaskResult(outputs=[path], steps=self.plan(params),
                          data={"example": params.name})


class _Example:
    """The scripts of artdata$mkexamples: the calls, with what is not IRAF's default."""

    def __init__(self, params, image: str, folder: Path):
        self.name, self.image, self.folder = params.name, image, folder
        self.seed, self.nseed = params.oseed, params.nseed
        self.comments = params.comments

    def run(self, task: str, **given) -> None:
        from ..core.registry import get_task

        if task not in ("starlist", "gallist", "mkheader"):
            given.setdefault("comments", self.comments)
        task = get_task(task)
        if hasattr(task, "scratch"):
            task.scratch = str(self.folder / "x")[:-1]
        task.execute(task.Params(**given))

    def make(self) -> None:
        kind = self.name
        if kind in ("galcluster", "galfield", "globular", "starfield"):
            self.field()
        elif kind in ("henear", "henear1d", "heneardc", "spectrum"):
            self.one_dimension()
        elif kind.startswith("ec"):
            self.echelle()
        elif kind == "multifiber":
            self.fibres()
        else:
            self.long_slit()

    def noise(self, rdnoise: float) -> None:
        self.run("mknoise", input=[self.image], gain=1.0, rdnoise=rdnoise, poisson=True,
                 seed=self.nseed)

    def field(self) -> None:
        listing = str(self.folder / "objects")
        stars = {"starlist": listing, "sseed": self.seed, "lseed": self.seed}
        galaxies = {"gallist": listing, "ar": 0.7, "sseed": self.seed + 1,
                    "lseed": self.seed + 1}
        look = {"background": 1000.0, "magzero": 7.0, "gain": 3.0}
        if self.name == "galcluster":
            title = "Example artificial galaxy cluster"
            self.run("gallist", ngals=100, spatial="hubble", luminosity="schecter",
                     egalmix=0.8, **galaxies)
            self.run("gallist", ngals=500, **galaxies)
            self.run("starlist", nstars=100, **stars)
        elif self.name == "galfield":
            title = "Example artificial galaxy field"
            self.run("gallist", ngals=1000, power=0.45, eradius=10.0, **galaxies)
            self.run("starlist", nstars=100, **stars)
            look = {"background": 400.0, "magzero": 5.5, "gain": 5.0}
        elif self.name == "globular":
            title = "Example artificial globular cluster"
            self.run("starlist", nstars=5000, spatial="hubble", luminosity="bands", **stars)
        else:
            title = "Example artificial uniform star field"
            self.run("starlist", nstars=1000, **stars)
        self.run("mkobjects", input=[self.image], objects=[listing], title=title,
                 rdnoise=10.0, poisson=True, seed=self.nseed, **look)

    def one_dimension(self) -> None:
        naps = 1 if self.name == "henear1d" else self.seed
        if naps < 1:
            advice.fail(f"{naps} spectra", "for this example --oseed is how many: 1 or more")
        for k in range(1, naps + 1):
            common = {"input": [self.image], "ap": k, "naps": naps}
            if self.name == "spectrum":
                self.run("mk1dspec", wstart=4210.0, wend=7362.7, title="Artificial Spectrum",
                         header=_OBJECT, continuum=k * 100.0, nlines=50, gfwhm=24.0,
                         seed=self.seed, **common)
                continue
            common.update(title="Helium-Neon-Argon Arc Example", continuum=0.5,
                          temperature=0.0, gfwhm=14.0)
            if self.name == "heneardc":
                self.run("mk1dspec", wstart=4210.0, wend=7362.7, header=_ARC,
                         lines=["mkexamples$henear1.dat"], **common)
            else:
                self.run("mk1dspec", wstart=4209.0 + k, wend=7361.7 + k, header="",
                         lines=["mkexamples$henear2.dat"], **common)
        if self.name.startswith("henear") and self.name != "heneardc":
            self.run("mkheader", images=[self.image], headers=[_ARC], append=False)
        self.noise(3.0 if self.name == "spectrum" else 10.0)

    def echelle(self) -> None:
        kind = self.name
        common = {"images": [self.image], "norders": 10, "xc": 235.5}
        arc = {"header": _ARC, "continuum": 20.0, "temperature": 0.0, "sigma": 0.05,
               "lines": ["mkexamples$ecthorium.dat"]}
        if kind == "ecarc2d":
            self.run("mkechelle", profile="slit", width=20.0, scattered=10.0, **common, **arc)
        elif kind == "ecarc":
            self.run("mkechelle", profile="extracted", width=20.0, **common, **arc)
        elif kind == "ecarcdc":
            self.run("mkechelle", profile="extracted", width=20.0, **common, **arc,
                     **_LINEAR)
        elif kind == "echelle":
            self.run("mkechelle", profile="extracted", width=20.0, header=_OBJECT,
                     nrandom=100, sigma=0.5, seed=10, **common, **_LINEAR)
        else:
            self.run("mkechelle", width=4.0, scattered=25.0, header=_OBJECT, continuum=500.0,
                     temperature=7700.0, nrandom=500, sigma=0.5, seed=10, **common)
            self.run("mkechelle", clobber=True, profile="slit", width=20.0, scattered=10.0,
                     continuum=200.0, nrandom=20, peak=5.0, sigma=0.1, seed=11, **common)
        self.noise(10.0)

    def frame(self, spectra, title: str, header: str) -> None:
        listing = self.folder / "models"
        listing.write_text("".join(f"{line}\n" for line in spectra), encoding="utf-8")
        self.run("mk2dspec", input=[self.image], models=[str(listing)], title=title,
                 header=header)
        self.noise(3.0)

    def template(self, name: str, **given) -> str:
        """A spectrum for the frames, in the scratch folder."""
        path = str(self.folder / f"{name}.fits")
        self.run("mk1dspec", input=[path], header="", **given)
        return path

    def fibres(self) -> None:
        star = self.template("obj", nlines=50, gfwhm=24.0, seed=self.seed)
        self.frame([f"{star} .{k} gauss 3 0 {k}0.{k} .002" for k in range(1, 10)],
                   "Example artificial multifiber image", STANDARD)

    def long_slit(self) -> None:
        which = {"lsarc": 5, "lsgal": 6, "lsobj": 1}.get(self.name, self.seed)
        header = {"lsarc": _ARC, "lsgal": _OBJECT, "lsobj": _OBJECT}.get(self.name, STANDARD)
        ends = {"wstart": float(4209 + which), "wend": float(7361 + which)}
        sky = {"temperature": 5800.0, "nlines": 20, "peak": 1.0, "gfwhm": 12.0}
        light, wide = 10, 90
        if which == 4:
            sky = {"temperature": 8000.0}
        elif which == 5:
            light = 100
            sky = {"continuum": 0.5, "temperature": 0.0, "gfwhm": 14.0,
                   "lines": ["mkexamples$henear2.dat"]}
        elif which == 6:
            wide = 200
        spectra = []
        if which not in (3, 4, 5):
            star = {"temperature": 10000.0} if which == 2 else {
                "temperature": 7000.0, "nlines": 50, "seed": which + 1, "gfwhm": 23.5}
            shape = "10 gauss 30" if which == 6 else "1 gauss 3"
            spectra.append(f"{self.template('obj', **star, **ends)} {shape} 0 50 .002")
        spectra.append(f"{self.template('bkg', **sky, **ends)} {light} slit {wide} 0 50 0")
        self.frame(spectra, "Example artificial long slit image", header)
