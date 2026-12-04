"""daophot -- PSF photometry in crowded fields, IRAF's noao.digiphot.daophot.

Stetson's DAOPHOT II as NOAO carried it into IRAF 2.18, ported routine by routine in
core/daophot/ and held to IRAF's own binary, run through PyRAF on the same pixels:
the same PSF, the same files, the same messages.

The parameters keep IRAF's names and defaults, datapars' and daopars' together (harwood
has no psets). File names follow IRAF's: obj.fits gives obj.psf.fits, obj.pst, obj.pso,
obj.psg in this run's directory when no name is given.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field

from ..core import advice, apphot_text
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult
from .photometry import _DataPars, _observed

PACKAGE = "daophot"

WHY = {
    "read": "The photometry list gives each star's position, sky and magnitude: the PSF "
            "starts from phot's aperture measurement, and the sky is not fitted again.",
    "select": "The brightest stars first, each kept only if no star brighter than it lies "
              "within psfrad + fitrad + 2 pixels, none of its pixels within fitrad is "
              "below datamin (or above datamax, unless saturated stars are allowed), and "
              "it is not too near the edge. A neighbour inside the PSF radius would be "
              "averaged into the PSF as if it were wing.",
    "stars": "Each star named in the PSF star list (by id, or the nearest within matchrad "
             "of its position) is checked as pstselect checks it: a star with a low bad "
             "pixel within fitrad cannot be a PSF star.",
    "analytic": "An analytic function -- gauss, lorentz, moffat15, moffat25, penny1, "
                "penny2 -- fitted to all the PSF stars at once within fitrad: each star's "
                "position and height, and the function's widths, then its other "
                "parameters freed one by one as the scatter settles. With a list or "
                "auto, each is tried and the smallest scatter kept.",
    "tables": "What the function leaves is averaged, star by star, onto a grid twice as "
              "fine as the pixels and out to psfrad: one table for a PSF constant over "
              "the frame (varorder 0), three for one varying linearly (1), six "
              "quadratically (2). nclean passes down-weight the pixels a star's "
              "neighbours spoil.",
    "neighbours": "The .psg file lists each PSF star with the stars near enough to "
                  "affect its fit, group by group, for nstar to fit them together and "
                  "substar to take the neighbours out: the way to a cleaner PSF.",
    "saturated": "With saturated = yes, the saturated PSF stars are fitted with the PSF "
                 "made without them -- by their wings, the saturated pixels left out -- "
                 "and the tables made again with them at half weight.",
    "peak": "Each star alone fitted with the PSF within fitrad: its brightness and, with "
            "recenter, its position, and with fitsky its sky; the pixels weighted by "
            "their expected noise (photons, read noise, flaterr and proferr) and, once "
            "the fit settles, down-weighted the more they stray (clipexp, cliprange). "
            "Neighbours are not fitted: for a crowded field, nstar or allstar.",
    "seepsf": "The PSF evaluated on an image: the analytic function integrated over each "
              "pixel plus the tables interpolated, at the star's place on the frame for "
              "a variable PSF, scaled to the magnitude asked for.",
    "write": "The PSF is an image whose header carries the function and whose planes are "
             "the tables, written with the figures IRAF writes, so that IRAF's tasks "
             "read it and harwood's read what IRAF's would.",
    "group": "Stars are tied into one group when the light of one, at the other's fitting "
             "radius, exceeds critsnratio times the noise there: the stars of a group must "
             "be fitted together, and those of different groups can be fitted apart. A "
             "star with no magnitude is given one from its peak, as IRAF does.",
    "grpselect": "Only the groups with between min_group and max_group stars are kept, "
                 "renumbered in order: to send the big groups to another pass (or to "
                 "allstar), and the small ones to nstar.",
    "pfmerge": "The lists are concatenated as they are, the first file's header kept: to "
               "fit, in one pass, stars found in several.",
    "nstar": "Each group fitted at once: every star's brightness and, with recenter, its "
             "position, the pixels weighted by their noise and, after the third "
             "iteration, by how far they stray. Stars that fade below the noise or merge "
             "with a neighbour are dropped, and the group fitted again without them.",
    "allstar": "All the stars fitted together, regrouped at every iteration: a star whose "
               "fit has settled is subtracted from the image and leaves, so the groups "
               "shrink as the fit goes. The sky can be measured again (fitsky) on the "
               "image with the stars removed. What is left is the subtracted image.",
    "substar": "The PSF, scaled to each star's magnitude and placed at its position, is "
               "subtracted out to psfrad: what is left shows how good the PSF and the fits "
               "were, and the neighbours of PSF stars can be removed before the PSF is "
               "made again.",
    "addstar": "The PSF is added at each position, scaled to its magnitude, with Poisson "
               "noise from the gain: artificial stars, found and measured again, tell how "
               "complete the photometry is and how biased.",
    "daotest": ("IRAF's daotest, on the same frame (daophot$test/fits3.fits) with the "
                  "same parameters: daofind, phot, pstselect, psf (star 10 by the cursor "
                  "file IRAF uses), peak, group, grpselect, nstar, allstar, substar and "
                  "addstar one after the other, each file put in the log. The numbers can "
                  "be held line by line to the log IRAF's daotest writes."),
    "daoedit": ("At each star the cursor names: the marginal centroid in a box of cbox, "
                  "the radial profile out to annulus + dannulus + 1, the sky as the "
                  "median of the annulus clipped once at 3 sigma, the FWHM where the "
                  "binned profile falls to half its peak, and the counts within the "
                  "largest aperture. A few bright, isolated stars give fwhmpsf; the sky "
                  "sigma gives datapars' sigma; the profile shows where the sky starts."),
}


class _DaoPars(TaskParams):
    """IRAF 2.18's daopars, with its defaults."""

    function: str = Field(
        "gauss", description="The PSF's analytic part: gauss, lorentz, moffat15, moffat25, "
                             "penny1, penny2; a comma list of them, the best kept; or "
                             "auto, all six tried.")
    varorder: int = Field(0, ge=-1, le=2, description="How the PSF varies over the frame: "
                          "-1 the function alone, 0 constant, 1 linearly, 2 quadratically "
                          "(1 needs 3 PSF stars, 2 needs 6).")
    nclean: int = Field(0, ge=0, description="Passes that down-weight the pixels of the "
                                             "PSF stars' neighbours in the tables.")
    saturated: bool = Field(False, description="Use the wings of saturated stars in the PSF.")
    matchrad: float = Field(3.0, ge=0, description="Radius, in scale units, within which a "
                                                   "position names a star of the list.")
    psfrad: float = Field(11.0, gt=0, description="Radius of the PSF model, in scale units.")
    fitrad: float = Field(3.0, gt=0, description="Fitting radius, in scale units.")
    recenter: bool = Field(True, description="Fit the stars' positions too.")
    fitsky: bool = Field(False, description="Fit the sky of each group again.")
    groupsky: bool = Field(True, description="One sky for a group, not one per star.")
    sannulus: float = Field(0.0, ge=0, description="Inner radius of the sky annulus, scale "
                                                   "units (allstar's sky refit).")
    wsannulus: float = Field(11.0, ge=0, description="Width of that annulus, scale units.")
    flaterr: float = Field(0.75, ge=0, le=100, description="Flat field error, percent.")
    proferr: float = Field(5.0, ge=0, le=100, description="Profile (interpolation) error, "
                                                          "percent.")
    maxiter: int = Field(50, ge=1, le=100, description="Most fitting iterations.")
    clipexp: int = Field(6, ge=0, le=8, description="Exponent of the down-weighting of "
                                                    "discrepant pixels.")
    cliprange: float = Field(2.5, ge=0, le=10, description="Where that down-weighting "
                                                           "halves, in sigma.")
    mergerad: float | None = Field(None, ge=0, description="Radius within which two stars "
                                   "merge, scale units. Empty is IRAF's INDEF: from the "
                                   "FWHM.")
    critsnratio: float = Field(1.0, ge=0, description="S/N ratio that ties two stars into "
                                                      "one group.")
    maxnstar: int = Field(10000, ge=1, le=50000, description="Most stars fitted.")
    maxgroup: int = Field(60, ge=1, le=100, description="Most stars in one group.")


def _noise(params, header=None) -> tuple[float, float]:
    """The gain and read noise: from the keywords datapars names (gain, ccdread), when
    the header has them, as IRAF's dp_padu and dp_rdnoise read them; else epadu and
    readnoise."""
    epadu, readnoise = params.epadu, params.readnoise
    if header is not None:
        if params.gain and params.gain in header:
            epadu = float(header[params.gain])
        if params.ccdread and params.ccdread in header:
            readnoise = float(header[params.ccdread])
    return epadu, readnoise


def _daopars(params, header=None):
    from ..core.daophot.psf import DaoPars

    epadu, readnoise = _noise(params, header)
    return DaoPars(function=params.function, varorder=params.varorder,
                   nclean=params.nclean, saturated=params.saturated,
                   matchrad=params.matchrad, psfrad=params.psfrad, fitrad=params.fitrad,
                   scale=params.scale, fwhmpsf=params.fwhmpsf, datamin=params.datamin,
                   datamax=params.datamax, readnoise=readnoise, epadu=epadu,
                   flaterr=params.flaterr, proferr=params.proferr, maxiter=params.maxiter)


def _pixels(image: str):
    """The image as IRAF's imgs2r gives it: single precision."""
    import numpy as np

    from ..core import images

    data, header = images.read(image)
    if data.ndim != 2:
        advice.fail(f"{image} is not a two-dimensional image",
                    "give one image, or a section of one: image[*,*,1]")
    return np.asarray(data, dtype=np.float32), header


def _psf_path(name) -> Path:
    """A PSF image named as IRAF names it, with or without its extension."""
    from ..core import images

    return images.parse(str(name)).path


def _fits_name(path) -> Path:
    from ..core import images

    path = Path(str(path))
    return path if images.is_fits_name(path) else Path(f"{path}.fits")


# --------------------------------------------------------------------------- pstselect

class PstselectParams(_DataPars, _DaoPars):
    image: str = Field(..., description="The image the stars are on.")
    photfile: Path = Field(..., description="Photometry list: phot's .mag (or any "
                           "daophot list, or harwood's table).",
                           json_schema_extra={"positional": True})
    pstfile: Path | None = Field(None, description="PSF star list to write. Left out, "
                                 "obj.pst in this run's directory.",
                                 json_schema_extra={"positional": True})
    maxnpsf: int = Field(25, ge=1, description="Most PSF stars selected.")
    verbose: bool = Field(True, description="Print IRAF's messages: each star taken.")


@register
class Pstselect(Task[PstselectParams]):
    """IRAF's pstselect: candidate PSF stars, the brightest isolated ones first."""

    name = "pstselect"
    package = PACKAGE
    description = "Select candidate PSF stars from a photometry list."
    Params = PstselectParams

    def plan(self, params: PstselectParams) -> list[Step]:
        return [Step("read", f"{params.image} and {params.photfile}", why=WHY["read"]),
                Step("select", f"up to {params.maxnpsf}, isolated by psfrad + fitrad + 2 "
                               f"= {params.psfrad + params.fitrad + 2:g} scale units",
                     why=WHY["select"]),
                Step("write", str(params.pstfile or "obj.pst in this run's directory"))]

    def execute(self, params: PstselectParams) -> TaskResult:
        from ..core import output
        from ..core.daophot import pstselect

        data, _ = _pixels(params.image)
        pars = _daopars(params)
        sel = pstselect.select(data, params.photfile, pars, params.maxnpsf)
        destination = params.pstfile or output.named_for(params.image, ".pst")
        pstselect.write(destination, sel, params.photfile, params.image, params.maxnpsf, pars)
        steps = self.plan(params)
        steps[1].measured = {"stars read": sel.nread, "selected": len(sel.ids)}
        messages = ["", f"Selecting PSF stars for image {params.image}",
                    f"\t{sel.nread} stars read from file {params.photfile}", ""] + sel.messages
        warnings = []
        if not sel.ids:
            warnings.append(advice.warn(
                "no star was fit to be a PSF star",
                "look at the reasons above; lower --psfrad or --fitrad, or check datamin "
                "and datamax against the image"))
        return TaskResult(outputs=[Path(destination)], steps=steps, warnings=warnings,
                          data={"selected": len(sel.ids), "read": sel.nread},
                          stdout=messages if params.verbose else None)


# --------------------------------------------------------------------------------- psf

class PsfParams(_DataPars, _DaoPars):
    image: str = Field(..., description="The image the PSF is made from.")
    photfile: Path = Field(..., description="Photometry list: phot's .mag, or pstselect's "
                           "input.", json_schema_extra={"positional": True})
    pstfile: Path | None = Field(None, description="The PSF stars: pstselect's .pst (by id, "
                                 "or by position with --no-matchbyid).",
                                 json_schema_extra={"positional": True})
    psfimage: Path | None = Field(None, description="PSF image to write. Left out, "
                                  "obj.psf.fits in this run's directory.")
    opstfile: Path | None = Field(None, description="The PSF stars used. Left out, obj.pso.")
    groupfile: Path | None = Field(None, description="The PSF stars and their neighbours, "
                                   "for nstar. Left out, obj.psg.")
    matchbyid: bool = Field(True, description="Find the PSF stars in the photometry list by "
                                              "id; off, by position within matchrad.")
    icommands: Path | None = Field(None, description="IRAF's cursor command file: 'x y 1 a' "
                                   "adds the star at x, y; ':a id' by number; f fits, w "
                                   "writes, q quits (writing if not yet), z starts again; "
                                   ":psfrad 7 and the like change a parameter.")
    verbose: bool = Field(True, description="Print IRAF's messages.")


@register
class Psf(Task[PsfParams]):
    """IRAF's psf in batch (interactive = no): the PSF from the stars of a .pst file --
    the analytic function and the tables -- written as IRAF writes it."""

    name = "psf"
    package = PACKAGE
    description = "Build the point spread function from stars of the image."
    Params = PsfParams

    def plan(self, params: PsfParams) -> list[Step]:
        tables = {-1: "none", 0: "1 (constant)", 1: "3 (linear)", 2: "6 (quadratic)"}
        return [Step("read", f"{params.image} and {params.photfile}", why=WHY["read"]),
                Step("stars", str(params.pstfile or "none given"), why=WHY["stars"]),
                Step("analytic", f"{params.function} within fitrad {params.fitrad:g}",
                     why=WHY["analytic"]),
                Step("tables", f"{tables[params.varorder]} out to psfrad {params.psfrad:g}"
                               + (f", {params.nclean} cleaning passes" if params.nclean
                                  else ""), why=WHY["tables"]),
                *([Step("saturated", "the saturated PSF stars fitted and taken in",
                        why=WHY["saturated"])] if params.saturated else []),
                Step("neighbours", str(params.groupfile or "obj.psg"), why=WHY["neighbours"]),
                Step("write", str(params.psfimage or "obj.psf.fits in this run's directory"),
                     why=WHY["write"])]

    def execute(self, params: PsfParams) -> TaskResult:
        from ..core import output
        from ..core.daophot import psfrun

        if params.pstfile is None and params.icommands is None:
            advice.fail("no PSF stars named",
                        "run pstselect for a .pst file and give it, or name the stars in "
                        "a cursor file (--icommands, ':a 65' for star 65)")
        if params.icommands is not None and not params.icommands.exists():
            advice.fail(f"no cursor file {params.icommands}", "check the name")
        data, header = _pixels(params.image)
        pars = _daopars(params, header)
        psfimage = _fits_name(params.psfimage or output.named_for(params.image, ".psf"))
        opst = Path(params.opstfile or output.named_for(params.image, ".pso"))
        group = Path(params.groupfile or output.named_for(params.image, ".psg"))
        given = str(params.psfimage) if params.psfimage else str(psfimage)[:-5]
        observed, notes = _observed(params, header)
        names = dict(image=params.image, image_given=params.image,
                     photfile=params.photfile, photfile_given=str(params.photfile),
                     pstfile=params.pstfile, pstfile_given=str(params.pstfile),
                     psfimage=psfimage, psfimage_given=given, psfname=str(psfimage),
                     opstfile=opst, opstfile_given=str(opst), groupfile=group,
                     groupfile_given=str(group))
        for p in (psfimage, opst, group):
            p.parent.mkdir(parents=True, exist_ok=True)
        if params.icommands is not None:
            run = psfrun.commands(data, names, pars, psfrun.read_cursor(params.icommands),
                                  matchbyid=params.matchbyid, observed=observed,
                                  overwrite=True)
        else:
            run = psfrun.run(data, names, pars, matchbyid=params.matchbyid,
                             observed=observed, overwrite=True)
        steps = self.plan(params)
        steps[1].measured = {"stars read": run.nstars, "PSF stars": run.npsf}
        warnings = [advice.warn(n, "name the keyword the headers use, or give the value "
                                   "(xairmass, ifilter, otime).") for n in notes]
        if run.result is None:
            warnings.append(advice.warn(f"no PSF was made: {run.error}", _PSF_FIX))
            return TaskResult(outputs=[], steps=steps, warnings=warnings,
                              data={"psf_stars": run.npsf, "error": run.error},
                              stdout=run.messages if params.verbose else None)
        r = run.result
        steps[2].measured = {"function": r.function, "norm scatter": f"{r.sigana:.4g}",
                             "parameters": ", ".join(f"{p:.4g}" for p in r.pars[:r.npars])}
        steps[3].measured = {"tables": int(r.lut.shape[0]) if r.lut.size else 0,
                             "size": f"{r.lut.shape[-1]} x {r.lut.shape[-1]}"
                             if r.lut.size else "-"}
        return TaskResult(
            outputs=run.outputs, steps=steps, warnings=warnings,
            data={"psf_stars": run.npsf, "function": r.function,
                  "scatter": float(r.sigana), "height": float(r.height),
                  "psfmag": float(r.psfmag)},
            history=[f"psf: function={r.function} varorder={params.varorder} "
                     f"psfrad={params.psfrad} fitrad={params.fitrad} "
                     f"nclean={params.nclean} stars={run.npsf}"],
            stdout=run.messages if params.verbose else None)


_PSF_FIX = ("look at the messages: too few stars for the tables wants more PSF stars "
            "(pstselect --maxnpsf) or a lower --varorder; a fit that does not converge, "
            "another --function or a better --fwhmpsf")


# ------------------------------------------------------------------------------ seepsf

class SeepsfParams(TaskParams):
    psfimage: str = Field(..., description="The PSF image (psf's output).")
    image: Path = Field(..., description="Image of the PSF to write.",
                        json_schema_extra={"positional": True})
    dimension: int | None = Field(None, ge=1, description="Side of the image, pixels (odd; "
                                  "an even one is made odd). Empty: the PSF's own size.")
    xpsf: float | None = Field(None, description="x on the frame where a variable PSF is "
                               "evaluated. Empty: the PSF's centre.")
    ypsf: float | None = Field(None, description="y on the frame, likewise.")
    magnitude: float | None = Field(None, description="Magnitude the PSF is scaled to. "
                                    "Empty: the PSF star's.")


@register
class Seepsf(Task[SeepsfParams]):
    """IRAF's seepsf: the PSF as an image, to look at or to subtract by hand."""

    name = "seepsf"
    package = PACKAGE
    description = "Evaluate a daophot PSF on an image."
    Params = SeepsfParams

    def plan(self, params: SeepsfParams) -> list[Step]:
        return [Step("seepsf", params.psfimage, why=WHY["seepsf"]),
                Step("write", str(params.image))]

    def execute(self, params: SeepsfParams) -> TaskResult:
        from ..core.daophot import psfimage

        path = _psf_path(params.psfimage)
        if not path.exists():
            advice.fail(f"no PSF image {params.psfimage}", "give the image psf wrote")
        psf = psfimage.read_psf(path)
        pixels, title = psfimage.seepsf_image(psf, params.dimension, params.xpsf,
                                              params.ypsf, params.magnitude)
        out = _fits_name(params.image)
        out.parent.mkdir(parents=True, exist_ok=True)
        psfimage.write_image(out, pixels, title, overwrite=True)
        steps = self.plan(params)
        steps[0].measured = {"function": ("gauss", "lorentz", "moffat15", "moffat25",
                                          "penny1", "penny2")[psf.function - 1],
                             "size": f"{pixels.shape[1]} x {pixels.shape[0]}",
                             "peak": f"{float(pixels.max()):.6g}"}
        return TaskResult(outputs=[out], steps=steps,
                          data={"size": int(pixels.shape[0]), "peak": float(pixels.max())})


# -------------------------------------------------------------------------------- peak

class PeakParams(_DataPars, _DaoPars):
    image: str = Field(..., description="The image the stars are on.")
    photfile: Path = Field(..., description="Photometry list: phot's .mag, or any daophot "
                           "list.", json_schema_extra={"positional": True})
    psfimage: str = Field(..., description="The PSF image (psf's output).",
                          json_schema_extra={"positional": True})
    peakfile: Path | None = Field(None, description="The fitted stars. Left out, obj.pk in "
                                  "this run's directory.",
                                  json_schema_extra={"positional": True})
    rejfile: Path | None = Field(None, description="The stars the fit failed on, apart. "
                                 "Left out, they go in peakfile with their error code.",
                                 json_schema_extra={"positional": True})
    verbose: bool = Field(True, description="Print IRAF's messages: each star and its fit.")


@register
class Peak(Task[PeakParams]):
    """IRAF's peak: each star of a list fitted with the PSF, one at a time."""

    name = "peak"
    package = PACKAGE
    description = "Fit the PSF to single stars."
    Params = PeakParams

    def plan(self, params: PeakParams) -> list[Step]:
        return [Step("read", f"{params.image}, {params.photfile} and {params.psfimage}",
                     why=WHY["read"]),
                Step("peak", f"within fitrad {params.fitrad:g}"
                             + (", recentred" if params.recenter else "")
                             + (", sky fitted" if params.fitsky else ""), why=WHY["peak"]),
                Step("write", str(params.peakfile or "obj.pk in this run's directory"))]

    def execute(self, params: PeakParams) -> TaskResult:
        from ..core import output
        from ..core.daophot import peak, photlist, psfimage

        path = _psf_path(params.psfimage)
        if not path.exists():
            advice.fail(f"no PSF image {params.psfimage}", "give the image psf wrote")
        data, header = _pixels(params.image)
        epadu, readnoise = _noise(params, header)
        fp = peak.FitPars(readnoise=readnoise, epadu=epadu, flaterr=params.flaterr,
                          proferr=params.proferr, datamin=params.datamin,
                          datamax=params.datamax, maxiter=params.maxiter,
                          recenter=params.recenter, fitsky=params.fitsky,
                          clipexp=params.clipexp, cliprange=params.cliprange)
        fitrad = float(params.fitrad) / params.scale
        psf = psfimage.read_psf(path, rpsfrad=params.psfrad, scale=params.scale)
        phot = photlist.read(params.photfile)
        run = peak.peakphot(data, phot, psf, fp, fitrad, psf.psfrad)
        destination = Path(params.peakfile or output.named_for(params.image, ".pk"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        observed, notes = _observed(params, header)
        names = dict(image=params.image, photfile=params.photfile,
                     psfimage_given=params.psfimage, peakfile=destination,
                     rejfile=params.rejfile)
        head = peak.header(names, fp, params.scale, float(psf.psfrad) * params.scale,
                           min(fitrad, float(psf.psfrad)) * params.scale, psf.psfmag,
                           observed)
        outputs = peak.write(names, run, head)
        good = sum(1 for s in run.stars if s.ier == peak.PKERR_OK)
        steps = self.plan(params)
        steps[1].measured = {"stars": len(phot), "fitted": good,
                             "failed": len(run.stars) - good}
        warnings = [advice.warn(n, "name the keyword the headers use, or give the value "
                                   "(xairmass, ifilter, otime).") for n in notes]
        return TaskResult(outputs=outputs, steps=steps, warnings=warnings,
                          data={"stars": len(phot), "fitted": good},
                          history=[f"peak: psf={params.psfimage} fitrad={params.fitrad} "
                                   f"recenter={params.recenter} fitsky={params.fitsky}"],
                          stdout=run.messages if params.verbose else None)



def _write_like(destination: Path, pixels, source: str, history: list[str]) -> Path:
    """An image written as IRAF's NEW_COPY of `source` writes it: its header and pixel
    type, the new pixels."""
    from astropy.io import fits

    from ..core import images, provenance

    header = images.read_header(source)
    pixtype = images.iraf_type(header)
    header = header.copy()
    for key in ("BSCALE", "BZERO"):
        header.remove(key, ignore_missing=True)
    provenance.stamp_header(header, history)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(images.as_type(pixels, pixtype), header).writeto(destination,
                                                                      overwrite=True)
    return destination


def _read_psf(params, scale=None):
    from ..core.daophot import psfimage

    path = _psf_path(params.psfimage)
    if not path.exists():
        advice.fail(f"no PSF image {params.psfimage}", "give the image psf wrote")
    return psfimage.read_psf(path, rpsfrad=params.psfrad,
                             scale=params.scale if scale is None else scale)


def _keyword_notes(notes):
    return [advice.warn(n, "name the keyword the headers use, or give the value "
                           "(xairmass, ifilter, otime).") for n in notes]


# ------------------------------------------------------------------------------- group

class GroupParams(_DataPars, _DaoPars):
    image: str = Field(..., description="The image the stars are on.")
    photfile: Path = Field(..., description="Photometry list: phot's .mag, or any daophot "
                           "list.", json_schema_extra={"positional": True})
    psfimage: str = Field(..., description="The PSF image (psf's output).",
                          json_schema_extra={"positional": True})
    groupfile: Path | None = Field(None, description="The groups. Left out, obj.grp in this "
                                   "run's directory.", json_schema_extra={"positional": True})
    verbose: bool = Field(True, description="Print IRAF's messages: the sizes of the groups.")


@register
class Group(Task[GroupParams]):
    """IRAF's group: the stars of a list in groups that must be fitted together."""

    name = "group"
    package = PACKAGE
    description = "Group stars whose light overlaps, for nstar."
    Params = GroupParams

    def plan(self, params: GroupParams) -> list[Step]:
        return [Step("read", f"{params.image}, {params.photfile} and {params.psfimage}",
                     why=WHY["read"]),
                Step("group", f"critsnratio {params.critsnratio:g}, fitrad "
                              f"{params.fitrad:g}", why=WHY["group"]),
                Step("write", str(params.groupfile or "obj.grp in this run's directory"))]

    def execute(self, params: GroupParams) -> TaskResult:
        from ..core import output
        from ..core.daophot import group, photlist

        data, header = _pixels(params.image)
        epadu, readnoise = _noise(params, header)
        psf = _read_psf(params)
        phot = photlist.read(params.photfile)
        fitrad = float(params.fitrad) / params.scale
        g = group.mkgroup(data, phot, psf, fitrad, psf.psfrad, params.critsnratio,
                          readnoise, epadu, params.datamin, params.datamax)
        destination = Path(params.groupfile or output.named_for(params.image, ".grp"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        observed, notes = _observed(params, header)
        names = dict(image=params.image, photfile=params.photfile,
                     psfimage_given=params.psfimage, groupfile=destination)
        head = group.header(names, params.scale, params.datamin, params.datamax, epadu,
                            readnoise, observed, float(psf.psfrad) * params.scale,
                            min(fitrad, float(psf.psfrad)) * params.scale, psf.psfmag,
                            params.critsnratio, params.maxgroup)
        group.write(destination, g, phot, head)
        sizes = [len(m) for m, _ in g.groups]
        steps = self.plan(params)
        steps[1].measured = {"stars": len(phot), "groups": len(sizes),
                             "largest": max(sizes, default=0)}
        warnings = _keyword_notes(notes)
        big = sum(1 for s in sizes if s > params.maxgroup)
        if big:
            warnings.append(advice.warn(
                f"{big} group(s) larger than maxgroup {params.maxgroup}: nstar will not "
                "fit them",
                "raise --critsnratio, split them off with grpselect for allstar, or use "
                "allstar, which regroups as it goes"))
        return TaskResult(outputs=[destination], steps=steps, warnings=warnings,
                          data={"stars": len(phot), "groups": len(sizes),
                                "largest": max(sizes, default=0)},
                          history=[f"group: psf={params.psfimage} "
                                   f"critsnratio={params.critsnratio}"],
                          stdout=g.messages if params.verbose else None)


# --------------------------------------------------------------------------- grpselect

class GrpselectParams(TaskParams):
    ingroupfile: Path = Field(..., description="The group file (group's, nstar's or "
                              "allstar's).")
    outgroupfile: Path = Field(..., description="The groups kept.",
                               json_schema_extra={"positional": True})
    min_group: int = Field(..., ge=0, description="Fewest stars in a group kept.",
                           json_schema_extra={"positional": True})
    max_group: int = Field(..., ge=0, description="Most stars in a group kept.",
                           json_schema_extra={"positional": True})
    verbose: bool = Field(True, description="Print IRAF's messages.")


@register
class Grpselect(Task[GrpselectParams]):
    """IRAF's grpselect: the groups of a group file within a range of sizes."""

    name = "grpselect"
    package = PACKAGE
    description = "Select groups of a group file by their number of stars."
    Params = GrpselectParams

    def plan(self, params: GrpselectParams) -> list[Step]:
        return [Step("grpselect", f"{params.min_group} to {params.max_group} stars",
                     why=WHY["grpselect"]),
                Step("write", str(params.outgroupfile))]

    def execute(self, params: GrpselectParams) -> TaskResult:
        from ..core.daophot import select

        if not params.ingroupfile.exists():
            advice.fail(f"no group file {params.ingroupfile}", "give group's .grp")
        params.outgroupfile.parent.mkdir(parents=True, exist_ok=True)
        messages = select.grpselect(params.ingroupfile, params.outgroupfile,
                                    params.min_group, params.max_group)
        return TaskResult(outputs=[params.outgroupfile], steps=self.plan(params),
                          stdout=messages if params.verbose else None)


# ----------------------------------------------------------------------------- pfmerge

class PfmergeParams(TaskParams):
    inphotfiles: list[Path] = Field(..., description="The photometry lists to merge.")
    outphotfile: Path = Field(..., description="The merged list.",
                              json_schema_extra={"positional": True})
    verbose: bool = Field(True, description="Print IRAF's messages.")


@register
class Pfmerge(Task[PfmergeParams]):
    """IRAF's pfmerge: several daophot lists in one, the first one's header kept."""

    name = "pfmerge"
    package = PACKAGE
    description = "Merge photometry lists into one."
    Params = PfmergeParams

    def plan(self, params: PfmergeParams) -> list[Step]:
        return [Step("pfmerge", ", ".join(str(p) for p in params.inphotfiles),
                     why=WHY["pfmerge"]),
                Step("write", str(params.outphotfile))]

    def execute(self, params: PfmergeParams) -> TaskResult:
        from ..core.daophot import select

        missing = [str(p) for p in params.inphotfiles if not Path(p).exists()]
        if missing:
            advice.fail(f"no such list: {', '.join(missing)}", "check the names")
        params.outphotfile.parent.mkdir(parents=True, exist_ok=True)
        messages = select.pfmerge(params.inphotfiles, params.outphotfile)
        return TaskResult(outputs=[params.outphotfile], steps=self.plan(params),
                          stdout=messages if params.verbose else None)


# ------------------------------------------------------------------------------- nstar

class NstarParams(_DataPars, _DaoPars):
    image: str = Field(..., description="The image the stars are on.")
    groupfile: Path = Field(..., description="The groups: group's .grp (or psf's .psg).",
                            json_schema_extra={"positional": True})
    psfimage: str = Field(..., description="The PSF image (psf's output).",
                          json_schema_extra={"positional": True})
    nstarfile: Path | None = Field(None, description="The fitted stars. Left out, obj.nst "
                                   "in this run's directory.",
                                   json_schema_extra={"positional": True})
    rejfile: Path | None = Field(None, description="The stars the fit dropped, apart. Left "
                                 "out, they go in nstarfile with their error code.",
                                 json_schema_extra={"positional": True})
    verbose: bool = Field(True, description="Print IRAF's messages: each group and star.")


def _fit_noise(params, header):
    epadu, readnoise = _noise(params, header)
    mergerad = None if params.mergerad is None else float(params.mergerad) / params.scale
    return epadu, readnoise, mergerad


@register
class Nstar(Task[NstarParams]):
    """IRAF's nstar: the stars of each group fitted together with the PSF."""

    name = "nstar"
    package = PACKAGE
    description = "Fit the PSF to groups of stars."
    Params = NstarParams

    def plan(self, params: NstarParams) -> list[Step]:
        return [Step("read", f"{params.image}, {params.groupfile} and {params.psfimage}",
                     why=WHY["read"]),
                Step("nstar", f"within fitrad {params.fitrad:g}, groups up to "
                              f"{params.maxgroup}"
                              + (", recentred" if params.recenter else "")
                              + (", sky fitted" if params.fitsky else ""), why=WHY["nstar"]),
                Step("write", str(params.nstarfile or "obj.nst in this run's directory"))]

    def execute(self, params: NstarParams) -> TaskResult:
        from ..core import output
        from ..core.daophot import nstar

        if not params.groupfile.exists():
            advice.fail(f"no group file {params.groupfile}", "run group for one")
        data, header = _pixels(params.image)
        epadu, readnoise, mergerad = _fit_noise(params, header)
        p = nstar.NstarPars(readnoise=readnoise, epadu=epadu, flaterr=params.flaterr,
                            proferr=params.proferr, datamin=params.datamin,
                            datamax=params.datamax, maxiter=params.maxiter,
                            recenter=params.recenter, fitsky=params.fitsky,
                            groupsky=params.groupsky, clipexp=params.clipexp,
                            cliprange=params.cliprange, mergerad=mergerad,
                            maxgroup=params.maxgroup)
        psf = _read_psf(params)
        fitrad = float(params.fitrad) / params.scale
        groups = nstar.read_groups(params.groupfile)
        run = nstar.nphot(data, groups, psf, p, fitrad, psf.psfrad)
        destination = Path(params.nstarfile or output.named_for(params.image, ".nst"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        observed, notes = _observed(params, header)
        names = dict(image=params.image, groupfile=params.groupfile,
                     psfimage_given=params.psfimage, nstarfile=destination,
                     rejfile=params.rejfile)
        head = nstar.header(names, p, params.scale, psf.psfmag,
                            float(psf.psfrad) * params.scale,
                            min(fitrad, float(psf.psfrad)) * params.scale,
                            params.mergerad, observed)
        outputs = nstar.write(names, run, head)
        good = sum(1 for r in run.rows if r[-1] == nstar.NSTERR_OK)
        steps = self.plan(params)
        steps[1].measured = {"groups": len(groups), "stars": len(run.rows), "fitted": good,
                             "dropped": len(run.rows) - good}
        return TaskResult(outputs=outputs, steps=steps, warnings=_keyword_notes(notes),
                          data={"groups": len(groups), "stars": len(run.rows),
                                "fitted": good},
                          history=[f"nstar: psf={params.psfimage} fitrad={params.fitrad} "
                                   f"recenter={params.recenter} fitsky={params.fitsky}"],
                          stdout=run.messages if params.verbose else None)


# ----------------------------------------------------------------------------- allstar

class AllstarParams(_DataPars, _DaoPars):
    image: str = Field(..., description="The image the stars are on.")
    photfile: Path = Field(..., description="Photometry list: phot's .mag, or any daophot "
                           "list.", json_schema_extra={"positional": True})
    psfimage: str = Field(..., description="The PSF image (psf's output).",
                          json_schema_extra={"positional": True})
    allstarfile: Path | None = Field(None, description="The fitted stars. Left out, obj.als "
                                     "in this run's directory.",
                                     json_schema_extra={"positional": True})
    rejfile: Path | None = Field(None, description="The stars the fit dropped, apart. Left "
                                 "out, obj.arj; 'none' puts them in allstarfile.",
                                 json_schema_extra={"positional": True})
    subimage: Path | None = Field(None, description="The image with the fitted stars "
                                  "subtracted. Left out, obj.sub.fits.",
                                  json_schema_extra={"positional": True})
    verbose: bool = Field(True, description="Print IRAF's messages: each iteration and star.")


@register
class Allstar(Task[AllstarParams]):
    """IRAF's allstar: every star of the frame fitted with the PSF, regrouped as the fit
    goes, and the subtracted image."""

    name = "allstar"
    package = PACKAGE
    description = "Fit the PSF to all the stars of an image at once."
    Params = AllstarParams

    def plan(self, params: AllstarParams) -> list[Step]:
        return [Step("read", f"{params.image}, {params.photfile} and {params.psfimage}",
                     why=WHY["read"]),
                Step("allstar", f"within fitrad {params.fitrad:g}, up to {params.maxiter} "
                                f"iterations" + (", recentred" if params.recenter else "")
                                + (", sky measured again" if params.fitsky else ""),
                     why=WHY["allstar"]),
                Step("write", f"{params.allstarfile or 'obj.als'}, "
                              f"{params.subimage or 'obj.sub.fits'}")]

    def execute(self, params: AllstarParams) -> TaskResult:
        from ..core import output
        from ..core.daophot import allstar, photlist

        data, header = _pixels(params.image)
        epadu, readnoise, mergerad = _fit_noise(params, header)
        p = allstar.AllstarPars(readnoise=readnoise, epadu=epadu, flaterr=params.flaterr,
                                proferr=params.proferr, datamin=params.datamin,
                                datamax=params.datamax, maxiter=params.maxiter,
                                recenter=params.recenter, fitsky=params.fitsky,
                                groupsky=params.groupsky, clipexp=params.clipexp,
                                cliprange=params.cliprange, mergerad=mergerad,
                                maxgroup=params.maxgroup,
                                annulus=float(params.sannulus) / params.scale,
                                dannulus=float(params.wsannulus) / params.scale)
        psf = _read_psf(params)
        phot = photlist.read(params.photfile)
        fitrad = float(params.fitrad) / params.scale
        run = allstar.allstar(data, phot, psf, p, fitrad, psf.psfrad)
        destination = Path(params.allstarfile or output.named_for(params.image, ".als"))
        if params.rejfile is not None and str(params.rejfile).lower() == "none":
            rej = None
        else:
            rej = Path(params.rejfile or output.named_for(params.image, ".arj"))
        sub = _fits_name(params.subimage or output.named_for(params.image, ".sub"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        observed, notes = _observed(params, header)
        names = dict(image=params.image, photfile=params.photfile,
                     psfimage_given=params.psfimage, allstarfile=destination, rejfile=rej,
                     subimage_given=str(params.subimage) if params.subimage
                     else str(sub)[:-5])
        head = allstar.header(names, p, params.scale, psf.psfmag,
                              float(psf.psfrad) * params.scale,
                              min(fitrad, float(psf.psfrad)) * params.scale,
                              params.sannulus, params.wsannulus, params.mergerad, observed)
        outputs = allstar.write(names, run, head)
        outputs.append(_write_like(sub, run.subtracted, params.image,
                                   [f"allstar: {params.photfile} fitted with "
                                    f"{params.psfimage} and subtracted"]))
        good = sum(1 for r in run.rows if r[-1] == allstar.ALLERR_OK)
        steps = self.plan(params)
        steps[1].measured = {"stars": len(phot), "fitted": good,
                             "dropped": len(run.rows) - good,
                             "iterations": sum(1 for m in run.messages
                                               if m.startswith("NITER"))}
        warnings = _keyword_notes(notes)
        if len(phot) > params.maxnstar:
            warnings.append(advice.warn(
                f"{len(phot)} stars in the list, more than maxnstar {params.maxnstar}",
                "raise --maxnstar: IRAF reads only the first maxnstar"))
        return TaskResult(outputs=outputs, steps=steps, warnings=warnings,
                          data={"stars": len(phot), "fitted": good},
                          history=[f"allstar: psf={params.psfimage} fitrad={params.fitrad} "
                                   f"recenter={params.recenter} fitsky={params.fitsky}"],
                          stdout=run.messages if params.verbose else None)


# ----------------------------------------------------------------------------- substar

class SubstarParams(_DataPars, _DaoPars):
    image: str = Field(..., description="The image the stars are on.")
    photfile: Path = Field(..., description="The stars to subtract: nstar's, allstar's or "
                           "peak's output, or any daophot list.",
                           json_schema_extra={"positional": True})
    exfile: Path | None = Field(None, description="Stars not to subtract, by id: a .pst, "
                                "say, to keep the PSF stars and remove their neighbours.")
    psfimage: str = Field(..., description="The PSF image (psf's output).",
                          json_schema_extra={"positional": True})
    subimage: Path | None = Field(None, description="The subtracted image. Left out, "
                                  "obj.sub.fits in this run's directory.",
                                  json_schema_extra={"positional": True})
    verbose: bool = Field(True, description="Print IRAF's messages: each star.")


@register
class Substar(Task[SubstarParams]):
    """IRAF's substar: the fitted stars taken out of the image with the PSF."""

    name = "substar"
    package = PACKAGE
    description = "Subtract the fitted stars from an image."
    Params = SubstarParams

    def plan(self, params: SubstarParams) -> list[Step]:
        return [Step("read", f"{params.image}, {params.photfile} and {params.psfimage}",
                     why=WHY["read"]),
                Step("substar", f"out to psfrad {params.psfrad:g}"
                                + (f", except the stars of {params.exfile}"
                                   if params.exfile else ""), why=WHY["substar"]),
                Step("write", str(params.subimage or "obj.sub.fits in this run's "
                                                     "directory"))]

    def execute(self, params: SubstarParams) -> TaskResult:
        from ..core import output
        from ..core.daophot import photlist, substar

        data, _ = _pixels(params.image)
        psf = _read_psf(params)
        phot = photlist.read(params.photfile)
        exclude = ()
        if params.exfile is not None:
            if not params.exfile.exists():
                advice.fail(f"no exclude file {params.exfile}", "give a .pst, or leave it out")
            exclude = [int(i) for i in photlist.read(params.exfile).id]
        run = substar.substar(data, phot, psf, datamax=params.datamax, exclude=exclude)
        sub = _fits_name(params.subimage or output.named_for(params.image, ".sub"))
        out = _write_like(sub, run.image, params.image,
                          [f"substar: {params.photfile} subtracted with {params.psfimage}"])
        steps = self.plan(params)
        steps[1].measured = {"stars": len(phot), "subtracted": run.nsub,
                             "excluded": len(exclude)}
        return TaskResult(outputs=[out], steps=steps,
                          data={"stars": len(phot), "subtracted": run.nsub},
                          history=[f"substar: psf={params.psfimage} psfrad={params.psfrad}"],
                          stdout=run.messages if params.verbose else None)


# ----------------------------------------------------------------------------- addstar

class AddstarParams(_DataPars, _DaoPars):
    image: str = Field(..., description="The image to add stars to.")
    photfile: Path | None = Field(None, description="The stars to add (x, y, magnitude): a "
                                  "daophot list, or plain text with --simple-text. Left "
                                  "out, nstar stars at random.")
    psfimage: str = Field(..., description="The PSF image (psf's output).",
                          json_schema_extra={"positional": True})
    addimage: Path | None = Field(None, description="The image with the stars added. Left "
                                  "out, obj.add.fits in this run's directory; the stars "
                                  "go in the same name with .art.",
                                  json_schema_extra={"positional": True})
    minmag: float | None = Field(None, description="The brightest magnitude of "
                                 "the random stars.")
    maxmag: float | None = Field(None, description="The faintest magnitude of the random "
                                 "stars.")
    nstar: int = Field(100, ge=1, description="Number of random stars.")
    simple_text: bool = Field(False, description="The photfile is plain text: x y mag [id].")
    seed: int = Field(0, description="Seed of IRAF's generator: the same seed gives IRAF's "
                                     "stars and noise.")
    nimage: int = Field(1, ge=1, description="Images to make, each with new stars.")
    idoffset: int = Field(0, description="Added to the numbers of the stars.")
    verbose: bool = Field(True, description="Print IRAF's messages: each star added.")


@register
class Addstar(Task[AddstarParams]):
    """IRAF's addstar: artificial stars from the PSF, with noise, for completeness tests."""

    name = "addstar"
    package = PACKAGE
    description = "Add artificial stars to an image with the PSF."
    Params = AddstarParams

    def plan(self, params: AddstarParams) -> list[Step]:
        what = (str(params.photfile) if params.photfile else
                f"{params.nstar} at random, magnitudes {params.minmag} to {params.maxmag}")
        return [Step("read", f"{params.image} and {params.psfimage}", why=WHY["read"]),
                Step("addstar", what + f", seed {params.seed}", why=WHY["addstar"]),
                Step("write", str(params.addimage or "obj.add.fits in this run's "
                                                     "directory"))]

    def execute(self, params: AddstarParams) -> TaskResult:
        from ..core import output
        from ..core.daophot import photlist, substar

        stars = None
        if params.photfile is not None:
            if not params.photfile.exists():
                advice.fail(f"no star list {params.photfile}", "check the name")
            if params.simple_text:
                stars = substar.read_simple(params.photfile)
            else:
                p = photlist.read(params.photfile)
                stars = list(zip(p.id, p.x, p.y, p.mag, strict=True))
        elif params.minmag is None or params.maxmag is None:
            advice.fail("random stars need a magnitude range",
                        "give --minmag and --maxmag, or a photfile")
        data, header = _pixels(params.image)
        epadu, readnoise = _noise(params, header)
        psf = _read_psf(params)
        observed, notes = _observed(params, header)
        seeds = substar.seed3(params.seed)
        base = params.addimage or output.named_for(params.image, ".add")
        base = str(base)[:-5] if str(base).lower().endswith(".fits") else str(base)
        # IRAF: obj.art when no name is given, the given name with .art otherwise.
        art_base = (base if params.addimage else
                    str(output.named_for(params.image, ".art"))[:-4])
        outputs, added, messages = [], 0, []
        for j in range(1, params.nimage + 1):
            stem = f"{base}{j:03d}" if params.nimage > 1 else base
            img = Path(f"{stem}.fits")
            art = Path(f"{art_base}{j:03d}.art" if params.nimage > 1 else f"{art_base}.art")
            run = substar.addstar(data, psf, epadu, seeds, params.nstar, params.minmag,
                                  params.maxmag, stars=stars, offset=params.idoffset)
            _write_like(img, run.image, params.image,
                        [f"addstar: {len(run.rows)} stars from {params.psfimage}, "
                         f"seed {params.seed}"])
            names = dict(image=params.image, photfile=params.photfile or "",
                         psfimage=params.psfimage, addimage=stem, addfile=art)
            head = substar.add_header(names, params.scale, params.datamin, params.datamax,
                                      epadu, readnoise, float(psf.psfrad) * params.scale,
                                      params.fitrad, observed)
            art.write_text(head + "".join(substar.add_record(r) for r in run.rows),
                           encoding="utf-8")
            outputs += [img, art]
            added += len(run.rows)
            messages += [f"OUTPUT IMAGE: {img}"] + run.messages
        steps = self.plan(params)
        steps[1].measured = {"images": params.nimage, "stars added": added}
        return TaskResult(outputs=outputs, steps=steps, warnings=_keyword_notes(notes),
                          data={"images": params.nimage, "added": added},
                          history=[f"addstar: psf={params.psfimage} seed={params.seed}"],
                          stdout=messages if params.verbose else None)


# ----------------------------------------------------------------------------- daotest


_DAOTEST = Path(__file__).resolve().parent.parent / "data" / "iraf" / "daotest"


def _iraf_order(path):
    """daofind's list in the order IRAF's daofind writes it, line by line up the
    image, where harwood's puts the brightest first."""
    import numpy as np

    from ..core import catalog

    table = catalog.read(path)
    order = np.lexsort((np.floor(np.asarray(table["x"]) + 0.5),
                        np.floor(np.asarray(table["y"]) + 0.5)))
    table = table[order]
    table["id"] = np.arange(1, len(table) + 1)
    # The figures IRAF's .coo keeps (%-10.3f and the like), which phot then reads.
    for name in ("x", "y", "mag", "sharpness", "sround", "ground"):
        table[name] = np.round(np.asarray(table[name], dtype=np.float64), 3)
    catalog.write(table, path)
    return table


def _daofind_params(given: dict) -> dict:
    """daofind's parameters as its .coo header lists them: the task's defaults
    with what was given."""
    from ..core.registry import get_class

    model = get_class("daofind").Params
    values = {k: f.get_default(call_default_factory=True)
              for k, f in model.model_fields.items() if not f.is_required()}
    values.update(given)
    for key, default in (("scale", 1.0), ("emission", True), ("noise", "poisson"),
                         ("exposure", ""), ("airmass", ""), ("filter", ""),
                         ("obstime", ""), ("gain", ""), ("ccdread", ""),
                         ("datamin", None), ("datamax", None)):
        values.setdefault(key, default)
    return values


class DaotestParams(TaskParams):
    imname: str = Field(..., description="Name of the test image to make (and the stem of "
                                         "every file the test writes).")
    daologfile: Path | None = Field(None, description="The log. Left out, imname.log.")
    daoplotfile: Path | None = Field(None, description="IRAF's plot file of the PSF stars: "
                                     "accepted, not written (harwood's psf makes no "
                                     "plots from a cursor file).")


@register
class Daotest(Task[DaotestParams]):
    """IRAF's daotest: the whole daophot package run on IRAF's test frame, as a check
    that everything works here as it does in IRAF."""

    name = "daotest"
    package = PACKAGE
    description = "Run the daophot package on IRAF's test image."
    Params = DaotestParams

    def plan(self, params: DaotestParams) -> list[Step]:
        return [Step("daotest", f"{params.imname}.fits from daophot$test/fits3.fits",
                     why=WHY["daotest"]),
                Step("write", str(params.daologfile or f"{params.imname}.log"))]

    def execute(self, params: DaotestParams) -> TaskResult:
        import shutil

        from astropy.io import fits

        from ..core.registry import get_task

        im = params.imname
        image = Path(f"{im}.fits")
        log = Path(params.daologfile or f"{im}.log")
        if image.exists():
            advice.fail(f"the image {image} already exists", "give another --imname, or "
                        "delete it")
        if log.exists():
            advice.fail(f"the log file {log} already exists", "give another log name")
        image.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_DAOTEST / "fits3.fits", image)
        cmds = _DAOTEST / "cmds.dat"
        stdout = ["", "INITIALIZE THE DAOPHOT PACKAGE", ""]
        parts = ["INITIALIZE THE DAOPHOT PACKAGE\n\n"]

        def section(title):
            stdout.append(title)
            parts.append(("\n" if len(parts) > 1 else "") + title + "\n\n")

        def run(name, files=(), images=(), messages=True, **kw):
            result = get_task(name).run(kw)
            if messages and result.stdout:
                parts.append("\n".join(result.stdout) + "\n")
                parts.append("\n")
            for f in files:
                parts.append(Path(f).read_text(encoding="utf-8"))
            for f in images:
                parts.append(repr(fits.getheader(f)) + "\n")
            return result

        names = {k: f"{im}.{k}" for k in ("coo", "mag", "pst", "pso", "psg", "pk", "grp",
                                          "nst", "als", "arj", "art")}
        dpars = dict(fwhmpsf=2.0, sigma=10.0)
        section("TESTING THE DAOFIND TASK")
        run("daofind", files=(), messages=False, image=str(image),
            output=names["coo"], threshold=3.0, **dpars)
        table = _iraf_order(names["coo"])
        parts.append(apphot_text.daofind_file(
            _daofind_params(dict(threshold=3.0, **dpars)),
            Path(str(image)).stem, zip(table["x"], table["y"], table["mag"],
                                       table["sharpness"], table["sround"],
                                       table["ground"], table["id"], strict=True)))
        section("TESTING THE PHOT TASK")
        run("phot", files=[names["mag"]], messages=False, image=str(image),
            coords=names["coo"], output=names["mag"], annulus=6.0, dannulus=12.0,
            apertures=[3.0, 5.0], format="iraf", calgorithm="none", salgorithm="mode",
            **dpars)
        section("TESTING THE PSTSELECT TASK")
        run("pstselect", files=[names["pst"]], messages=False, image=str(image),
            photfile=names["mag"], pstfile=names["pst"], maxnpsf=1, verbose=False, **dpars)
        dao = dict(psfrad=5.0, fitrad=3.0, **dpars)
        section("TESTING THE PSF TASK")
        run("psf", images=[f"{im}.psf.fits"], files=[names["psg"], names["pso"]],
            messages=False, image=str(image), photfile=names["mag"],
            psfimage=f"{im}.psf.fits", opstfile=names["pso"], groupfile=names["psg"],
            icommands=cmds, verbose=False, **dao)
        section("TESTING THE PEAK TASK")
        run("peak", files=[names["pk"]], messages=False, image=str(image),
            photfile=names["mag"], psfimage=f"{im}.psf.fits", peakfile=names["pk"],
            verbose=False, **dao)
        section("TESTING THE GROUP TASK")
        run("group", files=[names["grp"]], image=str(image), photfile=names["mag"],
            psfimage=f"{im}.psf.fits", groupfile=names["grp"], critsnratio=0.2, **dao)
        section("TESTING THE GRPSELECT TASK")
        sel = Path(f"{im}.grp.2")
        run("grpselect", files=[sel], ingroupfile=Path(names["grp"]), outgroupfile=sel,
            min_group=1, max_group=1)
        sel.unlink()
        section("TESTING THE NSTAR TASK")
        run("nstar", files=[names["nst"]], messages=False, image=str(image),
            groupfile=Path(names["grp"]), psfimage=f"{im}.psf.fits",
            nstarfile=names["nst"], critsnratio=0.2, verbose=False, **dao)
        section("TESTING THE ALLSTAR TASK")
        run("allstar", files=[names["als"]], messages=False, image=str(image),
            photfile=names["mag"], psfimage=f"{im}.psf.fits", allstarfile=names["als"],
            rejfile="none", subimage=Path(f"{im}.sub.fits"), critsnratio=0.2,
            verbose=False, **dao)
        Path(f"{im}.sub.fits").unlink()
        section("TESTING THE SUBSTAR TASK")
        run("substar", images=[f"{im}.sub.fits"], messages=False, image=str(image),
            photfile=Path(names["nst"]), psfimage=f"{im}.psf.fits",
            subimage=Path(f"{im}.sub.fits"), verbose=False, **dao)
        section("TESTING THE ADDSTAR TASK")
        run("addstar", images=[f"{im}.add.fits"], files=[f"{im}.add.art"], messages=False,
            image=str(image),
            psfimage=f"{im}.psf.fits", addimage=Path(f"{im}.add.fits"), minmag=16.0,
            maxmag=18.0, nstar=3, verbose=False, **dao)
        parts.append("\nDAOPHOT PACKAGE TESTS COMPLETED\n")
        stdout += ["", "DAOPHOT PACKAGE TESTS COMPLETED", ""]
        log.write_text("".join(parts), encoding="utf-8")
        outputs = [image, log, Path(f"{im}.psf.fits"), Path(f"{im}.sub.fits"),
                   Path(f"{im}.add.fits")] + [Path(v) for v in names.values()
                                              if Path(v).exists()]
        warnings = []
        if params.daoplotfile:
            warnings.append(advice.warn(
                f"no plot file written ({params.daoplotfile})",
                "look at the PSF with seepsf, or at the stars in the window"))
        return TaskResult(outputs=outputs, steps=self.plan(params), warnings=warnings,
                          stdout=stdout)


# --------------------------------------------------------------------------- setimpars

_PSETS = ("datapars", "findpars", "centerpars", "fitskypars", "photpars", "daopars")
_PSET_DIR = Path(__file__).resolve().parent.parent / "data" / "iraf" / "daophot"
#: The tasks whose parameters an image's set holds: daophot's, and apphot's daofind
#: and phot, which IRAF's daophot runs with these psets.
_SET_TASKS = ("daofind", "phot", "pstselect", "psf", "peak", "group", "nstar", "allstar",
              "substar", "addstar")


def _pset_defaults(pset: str) -> list[tuple[str, str, str]]:
    """(name, type, default) of an IRAF pset, in its order, from its .par file."""
    import csv

    rows = []
    with open(_PSET_DIR / f"{pset}.par", encoding="utf-8") as f:
        for row in csv.reader(line for line in f if line.strip()
                              and not line.startswith("#")):
            if len(row) >= 4:
                rows.append((row[0], row[1], row[3]))
    if not any(name == "mode" for name, _, _ in rows):
        rows.append(("mode", "s", "al"))     # the CL's mode when a .par has none
    return rows


def _cl_value(text: str):
    """A value as dparam writes it: 'quoted' text, yes/no, INDEF, a number."""
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        return text[1:-1]
    if text.upper() == "INDEF":
        return None
    low = text.lower()
    if low in ("yes", "no"):
        return low == "yes"
    try:
        return int(text) if text.lstrip("+-").isdigit() else float(text)
    except ValueError:
        return text


def _read_pars(path: Path, pset: str | None = None) -> dict[str, dict]:
    """An image's .pars file ('pset.name = value' lines, as setimpars writes it), or
    one pset's file: dparam's 'name = value' lines or the .par file itself."""
    import csv

    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            key, _, value = line.partition("=")
            key = key.strip()
            if "." in key:
                ps, _, name = key.partition(".")
            elif pset:
                ps, name = pset, key
            else:
                continue
            out.setdefault(ps, {})[name] = _cl_value(value)
        elif pset and "," in line:
            row = next(csv.reader([line]))
            if len(row) >= 4:
                out.setdefault(pset, {})[row[0]] = _cl_value(row[3]) if row[3] else ""
    return out


def _cl_format(value, kind: str) -> str:
    """A value as PyRAF's dparam writes it."""
    if value is None:
        return "'INDEF'" if kind == "s" else "INDEF"
    if kind == "b" or isinstance(value, bool):
        return "yes" if value else "no"
    if kind == "s" or isinstance(value, (list, tuple)):
        if isinstance(value, (list, tuple)):
            value = ",".join(f"{v:g}" if isinstance(v, float) else str(v) for v in value)
        return f"'{value}'"
    if kind == "i":
        return str(int(value))
    return repr(float(value))



def _apply_set(values: dict[str, dict], reset=()) -> tuple[Path | None, int, set]:
    """Psets' values into harwood.yaml: params.daophot for the daophot tasks, each
    apphot task's own section for daofind and phot; a reset pset's names cleared.
    Returns (the file written or None, how many values changed, the names no
    harwood task has)."""
    import yaml

    from ..core import params as projparams
    from ..core.parfile import _coerce
    from ..core.registry import get_class

    if not values and not reset:
        return None, 0, set()
    project = projparams.find_project() or Path("harwood.yaml")
    document = {}
    if project.exists():
        document = yaml.safe_load(project.read_text(encoding="utf-8")) or {}
    sections = document.setdefault("params", {})
    names_of = {ps: [n for n, _, _ in _pset_defaults(ps)] for ps in _PSETS}
    changed = 0
    for task in _SET_TASKS:
        model = get_class(task).Params
        section = "daophot" if get_class(task).package == PACKAGE else task
        target = dict(sections.get(section) or {})
        for pset in reset:
            for name in names_of[pset]:
                target.pop(name, None)
        for given in values.values():
            for name, value in given.items():
                if name == "mode" or name not in model.model_fields:
                    continue
                field = model.model_fields[name]
                try:
                    value = model.__pydantic_validator__.validate_assignment(
                        model.model_construct(), name, value).__dict__[name]
                except Exception:
                    if isinstance(value, str):
                        value = _coerce(value, field.annotation, name, 0)
                if isinstance(value, Path):
                    value = str(value)
                default = field.get_default(call_default_factory=True)
                if value == default and type(value) is type(default):
                    target.pop(name, None)
                elif target.get(name) != value:
                    target[name] = value
                    changed += 1
        if target:
            sections[section] = target
        else:
            sections.pop(section, None)
    known = set().union(*(get_class(t).Params.model_fields for t in _SET_TASKS))
    # IRAF's display switches (mk*) change no number; phot's weighting is
    # harwood's only when it is IRAF's default, constant.
    skipped = {f"{ps}.{n}" for ps, given in values.items() for n, v in given.items()
               if n != "mode" and n not in known and not n.startswith("mk")
               and not (n == "weighting" and v == "constant")}
    for name in list(sections):
        if not sections[name]:
            sections.pop(name)
    project.write_text(yaml.safe_dump(document, sort_keys=False, allow_unicode=False),
                       encoding="utf-8")
    return project, changed, skipped


def _in_force() -> dict[str, list[tuple[str, str, object]]]:
    """Each pset's (name, type, value) in its order: the value harwood would use
    (phot's for the apphot psets, psf's for daopars), IRAF's own default for the
    switches harwood has not."""
    from ..core import params as projparams
    from ..core.registry import get_class

    use = {"datapars": ("phot", "daofind", "psf"), "findpars": ("daofind",),
           "centerpars": ("phot",), "fitskypars": ("phot",), "photpars": ("phot",),
           "daopars": ("psf", "allstar", "group")}
    resolved: dict[str, dict] = {}
    out = {}
    for pset in _PSETS:
        rows = []
        for name, kind, default in _pset_defaults(pset):
            value = _cl_value(default) if default else ""
            if kind.startswith("s") and default.upper() == "INDEF":
                value = "INDEF"
            for task in use[pset]:
                if task not in resolved:
                    resolved[task] = projparams.values(
                        projparams.resolve(task, get_class(task).Params))
                if name in resolved[task]:
                    value = resolved[task][name]
                    if kind.startswith("s") and value is None:
                        value = "INDEF" if name in ("otime", "ifilter") else ""
                    break
            rows.append((name, kind[0], value))
        out[pset] = rows
    return out


class SetimparsParams(TaskParams):
    image: str = Field(..., description="The image the parameters are for: its set is "
                                        "kept in image.pars beside it.")
    restore: bool = Field(True, description="Restore the image's last saved set "
                                            "(image.pars), when there is one.",
                          json_schema_extra={"positional": True})
    update: bool = Field(True, description="Save the set in force afterwards in "
                                           "image.pars.",
                         json_schema_extra={"positional": True})
    review: bool = Field(False, description="IRAF's eparam of each pset: in harwood, "
                                            "--editpar on a task does it.")
    parfile: Path | None = Field(None, description="A set to read instead of image.pars "
                                 "(one IRAF's setimpars wrote, too).")
    datapars: Path | None = Field(None, description="A datapars to read: dparam's "
                                  "output, or the .par file.")
    findpars: Path | None = Field(None, description="A findpars to read.")
    centerpars: Path | None = Field(None, description="A centerpars to read.")
    fitskypars: Path | None = Field(None, description="A fitskypars to read.")
    photpars: Path | None = Field(None, description="A photpars to read.")
    daopars: Path | None = Field(None, description="A daopars to read.")
    unlearn: bool = Field(False, description="With no file for a pset, go back to its "
                                             "defaults instead of keeping what is set.")


@register
class Setimpars(Task[SetimparsParams]):
    """IRAF's setimpars: an image's photometry parameters -- datapars, findpars,
    centerpars, fitskypars, photpars, daopars -- restored from the file kept for it
    and saved there again. In harwood they are set in harwood.yaml, for the daophot
    tasks and for daofind and phot."""

    name = "setimpars"
    package = PACKAGE
    description = "Save and restore an image's photometry parameters."
    Params = SetimparsParams

    def plan(self, params: SetimparsParams) -> list[Step]:
        return [Step("setimpars", f"{self._parsname(params)}"
                                  + (", restored" if params.restore else "")
                                  + (", updated" if params.update else ""),
                     why="One set of parameters per image, kept beside it: the FWHM, the "
                         "sky, the noise and the PSF radii of one frame are not those of "
                         "the next, and a reduction picked up later starts where it "
                         "stopped. The file is IRAF's: written by either, read by both.")]

    @staticmethod
    def _parsname(params) -> Path:
        from ..core import images

        raw = Path(str(params.image).split("[")[0])
        return raw.with_name(f"{images.strip_suffix(raw)}.pars")

    def execute(self, params: SetimparsParams) -> TaskResult:


        say = [f"Setting parameters for image {params.image} ..."]
        parsfile = self._parsname(params)
        source = params.parfile
        if source is None:
            if parsfile.exists() and params.restore:
                source = parsfile
        elif not Path(source).exists():
            say.append(f"File {source} does not exist ...")
            return TaskResult(outputs=[], steps=self.plan(params), stdout=say)
        values: dict[str, dict] = {}
        reset: list[str] = []
        if source is not None:
            say.append(f"Reading algorithm parameters from file {source} ...")
            values = _read_pars(Path(source))
        else:
            for pset in _PSETS:
                given = getattr(params, pset)
                if given is not None and Path(given).exists():
                    say.append(f"Reading {pset} parameters from file {given} ...")
                    values.update(_read_pars(Path(given), pset))
                elif params.unlearn:
                    say.append(f"Reading default {pset} parameters from disk ...")
                    reset.append(pset)
                else:
                    say.append(f"Reading current {pset} parameters from disk ...")

        project, changed, skipped = _apply_set(values, reset)
        outputs = [project] if project else []
        if params.review:
            say.append("review: run a task with --editpar to see and change these")
        if params.update:
            say.append(("Updating" if parsfile.exists() else "Creating")
                       + f" image parameter file {parsfile} ...")
            parsfile.write_text(self._dump(), encoding="utf-8")
            outputs.append(parsfile)
        warnings = []
        if skipped:
            warnings.append(advice.warn(
                f"not kept, no harwood task has them: {', '.join(sorted(skipped))}",
                "harwood's phot weights the aperture uniformly (weighting = constant); "
                "the magnitudes will differ from IRAF's with cone or gauss"))
        return TaskResult(outputs=outputs, steps=self.plan(params), warnings=warnings,
                          data={"changed": changed}, stdout=say)

    @staticmethod
    def _dump() -> str:
        """The set in force, as setimpars writes it with dparam."""
        lines = []
        for pset, rows in _in_force().items():
            lines += [f"{pset}.{name} = {_cl_format(value, kind)}"
                      for name, kind, value in rows]
            lines.append("# EOF")
        return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- daoedit



class DaoeditParams(TaskParams):
    image: str = Field(..., description="The image the stars are on.")
    icommands: Path = Field(..., description="IRAF's cursor command file: 'x y 1 a' "
                            "measures the star near x, y; ':fwhmpsf 2.8' sets a parameter "
                            "(':fwhmpsf' alone shows it); ':lpar datapars' lists a pset, "
                            "':unlearn daopars' resets one; q stops.",
                            json_schema_extra={"positional": True})


@register
class Daoedit(Task[DaoeditParams]):
    """IRAF's daoedit from a cursor file: the radial profile of each star marked, and
    the photometry parameters seen and set (in harwood.yaml, for the daophot tasks and
    for daofind and phot)."""

    name = "daoedit"
    package = PACKAGE
    description = "Measure star profiles and set the photometry parameters."
    Params = DaoeditParams

    def plan(self, params: DaoeditParams) -> list[Step]:
        return [Step("daoedit", f"{params.image}, keys from {params.icommands}",
                     why=WHY["daoedit"])]

    def execute(self, params: DaoeditParams) -> TaskResult:
        from ..core.daophot import daoedit, psfrun

        if not params.icommands.exists():
            advice.fail(f"no cursor file {params.icommands}", "check the name")
        data, _ = _pixels(params.image)
        nrows, ncols = data.shape
        current = {ps: {n: [k, v] for n, k, v in rows} for ps, rows in _in_force().items()}
        pset_of = {n: ps for ps, rows in current.items() for n in rows if n != "mode"}
        set_values: dict[str, dict] = {}
        reset: list[str] = []
        say, rows, warnings = [], [], []
        lastkey = None

        def val(pset, name):
            return current[pset][name][1]

        for x, y, key, cmd in psfrun.read_cursor(params.icommands):
            if key == "q":
                break
            if key == "a":
                prof = False
                if x is not None:
                    aps = val("photpars", "apertures")
                    if isinstance(aps, str):
                        aps = [float(a) for a in aps.replace(":", ",").split(",") if a]
                    try:
                        prof = daoedit.erprofile(
                            data, x, y, float(val("datapars", "scale") or 1.0),
                            float(val("centerpars", "cbox")),
                            float(val("fitskypars", "annulus")),
                            float(val("fitskypars", "dannulus")), list(aps))
                    except IndexError:
                        warnings.append(advice.warn(
                            f"the cursor at {x:g}, {y:g} is off the image "
                            f"({ncols} x {nrows}); IRAF stops here with 'Pixel "
                            "subscript out of bounds'", "check the cursor file's "
                                                        "coordinates"))
                if prof is False:
                    pass
                elif prof is None:
                    say.append("No data for computing radial profile")
                else:
                    if lastkey != "a":
                        say += ["", daoedit.BANNER]
                    say.append(prof.line())
                    rows.append({"x": float(prof.xcenter), "y": float(prof.ycenter),
                                 "sky": float(prof.median), "sigma": float(prof.sigma),
                                 "fwhm": float(prof.fwhmpsf), "counts": float(prof.counts),
                                 "mag": None if prof.mag is None else float(prof.mag)})
            elif key == ":":
                words = cmd.split()
                if words:
                    self._colon(words, current, pset_of, set_values, reset, say)
            elif key in ("r", "i", "g", "x", "y"):
                say.append(f"'{key}' draws the profile: in harwood, look at the star with "
                           "imexamine r")
            elif key == "?":
                pass
            else:
                say.append("Unknown or ambiguous keystroke command\a")
            lastkey = key
        project, changed, skipped = _apply_set(set_values, reset)
        if skipped:
            warnings.append(advice.warn(
                f"not kept, no harwood task has them: {', '.join(sorted(skipped))}",
                "harwood's phot weights the aperture uniformly (weighting = constant); "
                "the magnitudes will differ from IRAF's with cone or gauss"))
        steps = self.plan(params)
        if rows:
            fw = sorted(r["fwhm"] for r in rows)
            steps[0].measured = {"stars": len(rows), "median fwhm": f"{fw[len(fw) // 2]:.2f}"}
        return TaskResult(outputs=[project] if project else [], steps=steps,
                          warnings=warnings, data={"stars": rows, "changed": changed},
                          stdout=say)

    @staticmethod
    def _colon(words, current, pset_of, set_values, reset, say):
        """dp_ecolon."""
        from ..core.iraffmt import printf

        head = words[0]
        if head in ("lpar", "epar", "unlearn"):
            pset = next((p for p in _PSETS if p.startswith(words[1])), None) \
                if len(words) > 1 else None
            if pset is None:
                say.append("Unknown parameter set\a")
            elif head == "lpar":
                say += [f"{n:>12s} = {_cl_format(v, k)}" for n, (k, v)
                        in current[pset].items() if n != "mode"]
            elif head == "epar":
                say.append(f"epar {pset}: in harwood, a task's --editpar")
            else:
                reset.append(pset)
                set_values.pop(pset, None)
                for name, kind, default in _pset_defaults(pset):
                    current[pset][name] = [kind[0], _cl_value(default) if default else ""]
            return
        names = [n for n in pset_of if n.startswith(head)]
        if head in pset_of:
            names = [head]
        if len(names) != 1:
            say.append("Unknown or ambiguous colon command\a")
            return
        name = names[0]
        pset = pset_of[name]
        kind, value = current[pset][name]
        if len(words) == 1 or name == "noise":
            if kind == "r":
                shown = "INDEF" if value is None else printf(float(value), "g", 7)
            elif kind == "b":
                shown = "yes" if value else "no"
            elif kind == "i":
                shown = str(int(value))
            elif name == "noise":
                shown = str(value)
            else:
                if isinstance(value, (list, tuple)):
                    value = ",".join(f"{v:g}" for v in value)
                shown = f'"{"INDEF" if value is None else value}"'
            say.append(f"{name} = {shown}")
            return
        new = _cl_value(words[1])
        if kind == "s":
            new = words[1]
        current[pset][name] = [kind, new]
        set_values.setdefault(pset, {})[name] = new
