"""starfinder -- StarFinder (Diolaiti et al. 2000), PSF fitting in crowded stellar fields.

StarFinder is not IRAF: it is IDL code by E. Diolaiti and L. Schreiber (INAF, Bologna),
written for adaptive optics images and good for any field where the stars crowd, with its
window, XStarFinder. harwood carries it with its routines' names, ported routine by routine
in core/starfinder/ and held to the IDL code run in GDL (tests/test_starfinder_gdl.py).

Each task is a step of XStarFinder's: the PSF from the image (psf_extract, then halo_smooth;
or image_support; svpsf_extract, for a PSF that varies over the field),
the noise (gauss_noise_std), the stars (starfinder), and the tools around them
(image_background, image_model, replace_pix, compare_lists, match_coord), with the window's
defaults; xstarfinder is the window, which runs them. Coordinates in and out are 1-based, as
IRAF's and DS9's: StarFinder's are 0-based, and the tasks convert.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult

PACKAGE = "starfinder"

WHY = {
    "psf_stars": "Each star given moved to the brightest pixel within 11 pixels (as "
                 "XPsf_Extract's clicks are), repeats dropped, the brightest first.",
    "psf_background": "The background estimated with boxes of back_box times the FWHM "
                      "(image_background) and taken out.",
    "psf_combine": "The stars' boxes centred to a fraction of a pixel, normalized within "
                   "norm_rad FWHM of the peak and combined pixel by pixel; the secondary "
                   "sources fitted and taken out, twice.",
    "sv_peaks": "The peaks above threshold and below satur_lev, each the maximum of its "
                "search_box, or the stars of a list; the image cut in nx by ny regions.",
    "sv_combine": "In each region the nstar brightest centred to a fraction of a pixel, "
                  "normalized within norm_rad FWHM and combined by their median; with the "
                  "stars known, each one's neighbours taken out first.",
    "psf_saturated": "The saturated stars' cores replaced with the PSF scaled to their "
                     "wings, and the stars added to the PSF with their cores left out.",
    "sf_noise": "The noise of each pixel: an image given, or the photon noise from the gain "
                "and the Gaussian noise fitted to the histogram of the image less its 3 x 3 "
                "median.",
    "sf_search": "The background estimated; the maxima above threshold (in noise sigmas) "
                 "taken one by one from the brightest, each kept if it correlates with the "
                 "PSF to min_correlation and then fitted with its neighbours, the PSF and a "
                 "slanting plane in a box of 2 FWHM.",
    "sf_iterate": "The search done again on the image less the stars found, then all the "
                  "stars fitted again (n_iter times).",
    "background": "The median of each box (or the image median-filtered with the box), "
                  "interpolated between the boxes' centres over the whole image.",
    "halo": "Beyond the radius, each pixel replaced with the median of a box that widens "
            "with the distance from the peak, in radius and in azimuth: the noise of the "
            "wings goes and the core stays.",
    "support": "The pixels beyond the radius from the peak made zero, then those not joined "
               "to the peak above the threshold: the noise far from the star goes.",
    "psf_known": "With the stars already known, each PSF star's neighbours taken out first, "
                 "drawn with the PSF they were fitted with.",
    "window": "Each button runs one of the package's tasks, shown at the prompt as if it had "
              "been typed, and hands what it wrote to the next.",
    "model": "Each star the PSF moved to its place by a fraction of a pixel, scaled to its "
             "flux and added.",
    "replace": "Each bad pixel replaced with the median of the good pixels in a box about "
               "it, the box widened by 2 until it holds enough of them.",
    "pair": "Each star of the first list, in its order, paired with the nearest star of the "
            "second not yet taken, when it is within max_distance.",
    "match": "The reference stars matched to the nearest star of each list; the shift and "
             "rotation that bring those of list 2 onto those of list 1 fitted by "
             "Newton-Gauss, and applied to all of list 2.",
    "noise_fit": "The image less its median in patch x patch, the points beyond 3 sigma "
                 "dropped, the histogram binned until its half width spans 5 bins, and a "
                 "Gaussian fitted to it.",
}

#: XPsf_Extract's choices of combination, and STACK_COMBINE's AVGTYPE for each.
AVGTYPE = {"median": 2, "minimum": 1, "mean": 0}


def _image(path: str):
    """The image, its header and its bad pixels (core.starfinder.session.read_image)."""
    from ..core.starfinder.session import read_image

    return read_image(path)


def _write(path, data, header=None) -> Path:
    import numpy as np
    from astropy.io import fits

    from .modern import _stamped

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = _stamped(header) if header is not None else None
    fits.PrimaryHDU(np.asarray(data, np.float32), header=keep).writeto(path, overwrite=True)
    return path


def _read_array(path) -> object:
    import numpy as np
    from astropy.io import fits

    if not Path(path).is_file():
        advice.fail(f"'{path}' does not exist", "give a FITS image", FileNotFoundError)
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim == 2:
                return np.asarray(hdu.data, np.float32)
    advice.fail(f"'{path}' holds no 2-D image", "give a FITS image")


#: The table that tells the regions of a stack of PSFs, beside it in the file.
REGIONS = "REGIONS"


def _read_psf(path, shape=None):
    """A PSF, and the bounds of the regions when it is svpsf_extract's stack (StarFinder's
    SV_PAR, 0-based), None when it is one image. `shape` is the image's: the regions must
    cover it."""
    import numpy as np
    from astropy.io import fits

    if not Path(path).is_file():
        advice.fail(f"'{path}' does not exist", "give a FITS image", FileNotFoundError)
    with fits.open(path, memmap=False) as hdul:
        if REGIONS not in hdul or hdul[0].data is None or hdul[0].data.ndim != 3:
            return _read_array(path), None
        stack = np.asarray(hdul[0].data, np.float32)
        t = hdul[REGIONS].data
        # Pixels x1 to x2, 1-based: x1 - 1 <= x < x2 from 0, as PICK_REGION needs.
        sv = {"lx": np.unique(t["x1"]) - 1, "ux": np.unique(t["x2"]),
              "ly": np.unique(t["y1"]) - 1, "uy": np.unique(t["y2"])}
    sv = {k: v.astype(np.int64) for k, v in sv.items()}
    if sv["lx"].size * sv["ly"].size != stack.shape[0]:
        advice.fail(f"'{path}' has {stack.shape[0]} PSFs and "
                    f"{sv['lx'].size * sv['ly'].size} regions", "make it with svpsf_extract")
    if shape is not None and (sv["uy"][-1], sv["ux"][-1]) != tuple(shape):
        advice.fail(f"the regions of '{path}' cover {sv['ux'][-1]} x {sv['uy'][-1]} pixels "
                    f"and the image has {shape[1]} x {shape[0]}",
                    "make the PSFs from this image (svpsf_extract)")
    return stack, sv


#: A PSF whose total grows past this many times the box's, within some radius, is reported.
OVERSUBTRACTED = 1.05


def _upside_down(psf) -> bool:
    return not float(psf.max()) > -float(psf.min())


def _psf_advice(psfs, regions: bool = False) -> list:
    """What is wrong with the PSF extracted, or with the worst of a stack. Too much background
    taken out around the stars adds up over a large box: the total the PSF is divided by comes
    out small, and so do the fluxes measured with it; when it is negative, the PSF is upside
    down."""
    import numpy as np

    worst, radius, where = 1.0, 0, 0
    for n, psf in enumerate(psfs, 1):
        if _upside_down(psf):
            return [advice.problem(
                (f"the PSF of region {n} is upside down" if regions else
                 "the PSF is upside down: the total of its box is negative, because more "
                 "than the background was taken out around the stars"),
                "make it again with a smaller --psf-size")]
        y0, x0 = np.unravel_index(psf.argmax(), psf.shape)
        yy, xx = np.indices(psf.shape)
        away = np.ceil(np.hypot(yy - y0, xx - x0)).astype(int)
        grown = np.cumsum(np.bincount(away.ravel(), psf.ravel().astype(float)))
        if grown.max() / grown[-1] > worst:
            worst, radius, where = float(grown.max() / grown[-1]), int(grown.argmax()), n
    if worst <= OVERSUBTRACTED:
        return []
    faint = 2.5 * np.log10(worst)
    if regions:
        return [advice.warn(
            f"the PSF of region {where} is negative beyond {radius} pixels, and the fluxes "
            f"measured with it come out {faint:.2f} mag too faint",
            f"make them again with a --psf-size of about {2 * radius}")]
    return [advice.warn(
        f"the PSF is negative beyond {radius} pixels, and its total within them is "
        f"{worst:.2f} times the box's: the fluxes measured with it come out {faint:.2f} mag "
        "too faint",
        f"cut it there: harwood image_support PSF NEW --radius {radius} --normalize")]


def _positions(path, flux: bool = False):
    """1-based x, y (and the flux) of a catalogue -> 0-based arrays."""
    import numpy as np

    from ..core import catalog

    table = catalog.read(path)
    x, y = catalog.coordinates(table, path)
    # Less 1 in double precision: what starfinder wrote comes back to the last bit.
    out = [(np.asarray(v, float) - 1).astype(np.float32) for v in (x, y)]
    if flux:
        name = _flux_column(table)
        if name is None:
            advice.fail(f"'{path}' has no flux column", "name it flux")
        out.append(np.asarray(table[name], np.float32))
    return out


def _flux_column(table) -> str | None:
    names = {n.lower(): n for n in table.colnames}
    return next((names[k] for k in ("flux", "f", "col3") if k in names), None)


def _thresholds(text: str) -> list[float]:
    try:
        values = [float(v) for v in text.replace(" ", "").split(",") if v]
    except ValueError:
        values = []
    if not values:
        advice.fail(f"threshold '{text}' is not a list of numbers",
                    "give one or more detection thresholds separated by commas: 3,3")
    return values


# --------------------------------------------------------------------------- psf_extract

class PsfExtractParams(TaskParams):
    image: str = Field(..., description="The image.", json_schema_extra={"positional": True})
    stars: Path = Field(..., description="The stars that make the PSF: 1-based x, y, as "
                                         "daofind or DS9 give them.",
                        json_schema_extra={"positional": True})
    psf_size: int | None = Field(None, ge=8, description="The side of the PSF, in pixels "
                                                         "(XPsf_Extract asks for it too).")
    output: Path | None = Field(None, description="The PSF, an image normalized to 1. Left "
                                                  "out, this run's directory, as "
                                                  "obj.psf.fits.")
    secondary: Path | None = Field(None, description="Secondary sources near the PSF stars, "
                                                     "fitted and taken out: 1-based x, y.")
    known: Path | None = Field(None, description="The stars of the image already known "
                                                 "(starfinder's table): each PSF star's "
                                                 "neighbours are taken out.")
    known_psf: Path | None = Field(None, description="With known: the PSF they were fitted "
                                                     "with.")
    known_background: Path | None = Field(None, description="The background, an image "
                                                            "(starfinder's "
                                                            "background_out). Left out, it "
                                                            "is estimated once the known "
                                                            "stars are taken out.")
    background: Path | None = Field(None, description="Where to write the background "
                                                      "estimated.")
    repaired: Path | None = Field(None, description="Where to write the image with its "
                                                    "saturated stars repaired.")
    back_box: float = Field(9.0, gt=0, description="The background's boxes, in FWHMs.")
    n_fwhm_fit: float = Field(2.0, gt=0, description="The box the secondary sources are "
                                                     "fitted in, in FWHMs.")
    norm_rad: float = Field(1.0, ge=0, description="Each star normalized to its total "
                                                   "within this many FWHMs of its peak (0: "
                                                   "its whole total).")
    combine: Literal["median", "minimum", "mean"] = Field(
        "median", description="How the stars are combined, pixel by pixel.")
    upper_level: float | None = Field(None, description="The saturation level: a star whose "
                                                        "peak is at it or above is repaired. "
                                                        "Left out, no star is.")
    n_fwhm_match: float = Field(1.0, gt=0, description="Repair: the search box to place the "
                                                       "PSF on a saturated star, in FWHMs.")
    n_width: float = Field(3.0, gt=0, description="Repair: the box of the star's wings, in "
                                                  "widths of its saturated core.")
    mag_fac: int = Field(2, ge=1, description="Repair: the PSF's sub-pixel offsets tried, "
                                              "per pixel.")
    boxsize: int = Field(11, ge=0, description="Each star moved to the maximum within this "
                                               "box (as a click in XPsf_Extract); 0 or 1: "
                                               "where it is given.")


@register
class PsfExtract(Task[PsfExtractParams]):
    """The PSF from the stars of the image, as XPsf_Extract makes it."""

    name = "psf_extract"
    package = PACKAGE
    description = "The PSF from stars of the image, StarFinder's way."
    Params = PsfExtractParams

    def plan(self, params: PsfExtractParams) -> list[Step]:
        return [Step("stars", str(params.stars), why=WHY["psf_stars"]),
                Step("background", str(params.known_background) if params.known_background
                     else f"boxes of {params.back_box:g} FWHM", why=WHY["psf_background"]),
                Step("combine", f"{params.combine}, {params.psf_size} px",
                     why=WHY["psf_known" if params.known else "psf_combine"]),
                Step("saturated", "none" if params.upper_level is None
                     else f"at {params.upper_level:g} and above", why=WHY["psf_saturated"]),
                Step("write", str(params.output or "obj.psf.fits in this run's directory"))]

    def execute(self, params: PsfExtractParams) -> TaskResult:
        import numpy as np

        from ..core import output
        from ..core.starfinder import idl, lists, model, search
        from ..core.starfinder import psf as sfpsf

        if params.psf_size is None:
            advice.fail("psf_extract needs the side of the PSF",
                        "give --psf-size, in pixels: some 10 to 20 FWHM of the stars")
        if bool(params.known) != bool(params.known_psf):
            advice.fail("known and known_psf go together",
                        "give --known starfinder's table and --known-psf the PSF it used")
        if params.known and params.secondary:
            advice.fail("the secondary sources are among the stars known",
                        "give --known or --secondary, not both")
        data, header, _ = _image(params.image)
        kw = {}
        if params.known_background:
            back = _read_array(params.known_background)
            if back.shape != data.shape:
                advice.fail("the background is not of the image's size",
                            "give one of the same size")
            kw["background"] = back
        if params.known:
            xk, yk, fk = _positions(params.known, flux=True)
            old, sv = _read_psf(params.known_psf, data.shape)
            kw |= {"x_stars": xk, "y_stars": yk, "fluxes": fk, "psf_stars": old,
                   "sv_par": sv, "stars": model.image_model(xk, yk, fk, data.shape[1],
                                                            data.shape[0], old, **(sv or {}))}
        x_in, y_in = _positions(params.stars)
        if x_in.size == 0:
            advice.fail(f"{params.stars} has no stars", "daofind makes the list")
        upper = None
        if params.upper_level is not None and params.upper_level <= float(data.max()):
            upper = np.float32(params.upper_level)
        x, y = search.click_on_max(data, x_in, y_in, params.boxsize, upper)
        order = np.argsort(-data[y, x], kind="stable")
        x, y = x[order], y[order]
        if upper is not None and not (data[y, x] < upper).any():
            advice.fail("every star given is saturated",
                        "give at least one star whose peak is below upper_level")
        x2 = y2 = None
        if params.secondary:
            xs0, ys0 = _positions(params.secondary)
            x2_0, y2_0 = search.click_on_max(data, xs0, ys0, params.boxsize, upper)
            match = lists.compare_lists(x, y, x2_0, y2_0,
                                        max_distance=np.sqrt(2) * 1.5)
            if match.sub2[0] >= 0:
                x2, y2 = x2_0[match.sub2], y2_0[match.sub2]
        if params.known and not params.known_background:
            # Their neighbours go before they are combined, so the background must be the one
            # under them: estimated with the stars in, it is too high, and XStarFinder's
            # second PSF comes out negative around its core.
            peak = data[y, x] if upper is None else np.where(data[y, x] < upper, data[y, x], 0)
            k = int(np.argmax(peak))
            width = sfpsf.peak_fwhm(data, x=x[k], y=y[k], mag=3, cubic=True)
            kw["background"] = search.estimate_background(
                (data - kw["stars"]).astype(np.float32),
                idl.iround(np.float32(params.back_box) * width), cubic=True)
        e = sfpsf.psf_extract(x, y, data, params.psf_size, x2, y2,
                              n_fwhm_back=np.float32(params.back_box),
                              n_fwhm_fit=np.float32(params.n_fwhm_fit), upper_level=upper,
                              rad_norm=(np.float32(params.norm_rad) if params.norm_rad
                                        else None),
                              avgtype=AVGTYPE[params.combine],
                              n_fwhm_match=np.float32(params.n_fwhm_match),
                              n_width=np.float32(params.n_width), mag_fac=params.mag_fac,
                              **kw)
        destination = params.output or output.named_for(params.image, ".psf.fits")
        psf_header = _psf_header(header, e.psf_fwhm, x.size)
        outputs = [_write(destination, e.psf, psf_header)]
        if params.background:
            outputs.append(_write(params.background, e.background, header))
        n_satur = 0 if upper is None else int((data[y, x] >= upper).sum())
        if params.repaired:
            outputs.append(_write(params.repaired, e.image, header))
        steps = self.plan(params)
        steps[0].measured = {"stars": int(x.size),
                             "secondary": 0 if x2 is None else int(np.size(x2))}
        steps[2].measured = {"FWHM": f"{float(e.psf_fwhm):.3f} px"}
        steps[3].measured = {"repaired": n_satur}
        warnings = []
        if x.size < x_in.size:
            warnings.append(advice.warn(
                f"{x_in.size - x.size} of the stars given fell on the same maximum as another",
                "each star counts once; give stars further apart"))
        warnings += _psf_advice([e.psf])
        return TaskResult(outputs=outputs, steps=steps, warnings=warnings,
                          data={"fwhm": float(e.psf_fwhm), "stars": int(x.size),
                                "saturated": n_satur})


def _psf_header(header, fwhm, nstars):
    from astropy.io import fits

    out = fits.Header()
    out["PSFFWHM"] = (float(fwhm), "FWHM of the PSF, pixels (StarFinder's FWHM)")
    out["PSFSTARS"] = (int(nstars), "stars combined")
    if header is not None and "OBJECT" in header:
        out["OBJECT"] = header["OBJECT"]
    return out


# ------------------------------------------------------------------------- svpsf_extract

class SvpsfExtractParams(TaskParams):
    image: str = Field(..., description="The image.", json_schema_extra={"positional": True})
    psf_size: int | None = Field(None, ge=8, description="The side of each PSF, in pixels.")
    nx: int = Field(2, ge=1, description="Regions across the image.")
    ny: int = Field(2, ge=1, description="Regions up the image.")
    output: Path | None = Field(None, description="The PSFs, a cube with one plane for each "
                                                  "region and the table of the regions. Left "
                                                  "out, this run's directory, as "
                                                  "obj.svpsf.fits.")
    threshold: float | None = Field(None, description="The least height of a PSF star above "
                                                      "the background, in ADU. Left out, 50 "
                                                      "times the image's Gaussian noise.")
    satur_lev: float | None = Field(None, description="The saturation level: a star whose "
                                                      "peak is at it or above is not used.")
    nstar: int = Field(20, ge=1, description="Stars combined in each region, the brightest.")
    search_box: int = Field(9, ge=3, description="A star is the maximum of a box of this "
                                                 "side: wider, fewer close pairs.")
    smooth_box: int = Field(1, ge=1, description="The image median-filtered with this box "
                                                 "before the peaks are looked for (1: not "
                                                 "filtered; StarFinder's own default is 3).")
    norm_rad: float = Field(3.0, gt=0, description="Each star normalized to its total within "
                                                   "this many FWHMs of its peak.")
    noise_level: float | None = Field(None, description="Pixels of each star below this, in "
                                                        "ADU, are made zero.")
    cc_threshold: float | None = Field(None, description="Only the part of each PSF joined to "
                                                         "its peak above this is kept.")
    background: Path | None = Field(None, description="The background, an image. Left out, "
                                                      "it is estimated.")
    back_box: float = Field(9.0, gt=0, description="The background's boxes, in FWHMs.")
    stars: Path | None = Field(None, description="The stars to choose from, 1-based x, y, "
                                                 "instead of the image's peaks.")
    known_psf: Path | None = Field(None, description="With stars that have fluxes "
                                                     "(starfinder's table): the PSF they were "
                                                     "fitted with, to take each PSF star's "
                                                     "neighbours out.")


@register
class SvpsfExtract(Task[SvpsfExtractParams]):
    """The PSF of each region of the image, for a PSF that changes over the field."""

    name = "svpsf_extract"
    package = PACKAGE
    description = "The PSF of each region of an image, for one that varies over the field."
    Params = SvpsfExtractParams

    def plan(self, params: SvpsfExtractParams) -> list[Step]:
        return [Step("background", str(params.background) if params.background
                     else f"boxes of {params.back_box:g} FWHM", why=WHY["psf_background"]),
                Step("stars", str(params.stars) if params.stars
                     else f"peaks, {params.nx} x {params.ny} regions", why=WHY["sv_peaks"]),
                Step("combine", f"the {params.nstar} brightest, {params.psf_size} px",
                     why=WHY["sv_combine"]),
                Step("write", str(params.output or "obj.svpsf.fits in this run's directory"))]

    def execute(self, params: SvpsfExtractParams) -> TaskResult:
        import numpy as np

        from ..core import output
        from ..core.starfinder import idl, model, noise, search
        from ..core.starfinder import psf as sfpsf

        if params.psf_size is None:
            advice.fail("svpsf_extract needs the side of the PSFs",
                        "give --psf-size, in pixels: some 10 to 20 FWHM of the stars")
        if params.known_psf and not params.stars:
            advice.fail("known_psf goes with the stars fitted with it",
                        "give --stars starfinder's table")
        data, header, _ = _image(params.image)
        ny, nx = data.shape
        if params.psf_size > min(nx, ny):
            advice.fail("the PSF is larger than the image", "give a smaller --psf-size")
        if params.nx > nx // 3 or params.ny > ny // 3:
            advice.fail("the regions are smaller than 3 pixels", "give fewer --nx and --ny")
        satur = None if params.satur_lev is None else np.float32(params.satur_lev)
        kw = {}
        if params.known_psf:
            xs, ys, fs = _positions(params.stars, flux=True)
            old, sv_in = _read_psf(params.known_psf, data.shape)
            kw = {"x_stars": xs, "y_stars": ys, "fluxes": fs, "psf_stars": old,
                  "sv_par_in": sv_in,
                  "stars": model.image_model(xs, ys, fs, nx, ny, old, **(sv_in or {}))}
        elif params.stars:
            xs, ys = _positions(params.stars)
            kw = {"x_stars": xs, "y_stars": ys}
        steps = self.plan(params)
        if params.background:
            background = _read_array(params.background)
            if background.shape != data.shape:
                advice.fail("the background is not of the image's size",
                            "give one of the same size")
        else:
            usable = data if satur is None else np.where(data < satur, data, data.min())
            yp, xp = np.unravel_index(int(np.argmax(usable)), data.shape)
            fwhm = sfpsf.peak_fwhm(data, x=xp, y=yp, mag=3, cubic=True)
            box = idl.iround(np.float32(params.back_box) * fwhm)
            # without the stars known, as psf_extract does
            left = (data - kw["stars"]).astype(np.float32) if params.known_psf else data
            background = search.estimate_background(left, box, cubic=np.float32(-0.5))
            steps[0].measured = {"box": f"{int(box)} px"}
        threshold = params.threshold
        if threshold is None:
            sigma = noise.gauss_noise_std(data).std
            if sigma < 0:
                advice.fail("the Gaussian fit to the image's histogram did not settle",
                            "give --threshold, in ADU above the background")
            threshold = 50 * sigma
        try:
            e = sfpsf.svpsf_extract(
                data, background, threshold, params.nx, params.ny, params.psf_size,
                smoothbox=params.smooth_box, searchbox=params.search_box,
                nstar=params.nstar, satur_lev=satur, norm_rad=np.float32(params.norm_rad),
                noise_level=(None if params.noise_level is None
                             else np.float32(params.noise_level)),
                ccthreshold=params.cc_threshold, **kw)
        except sfpsf.NoStarInRegion as err:
            column, row = err.region
            advice.fail(f"no PSF star in region {column + 1}, {row + 1} (of {params.nx} x "
                        f"{params.ny}) above {threshold:.4g} ADU",
                        "lower --threshold, or cut the image in fewer regions (--nx, --ny)")
        destination = params.output or output.named_for(params.image, ".svpsf.fits")
        steps[1].measured = {"regions": len(e.nstars), "threshold": f"{threshold:.4g}"}
        steps[2].measured = {
            "stars in a region": f"{int(e.nstars.min())} to {int(e.nstars.max())}",
            "FWHM": f"{float(e.psf_fwhm.min()):.3f} to {float(e.psf_fwhm.max()):.3f} px"}
        warnings = []
        if e.nstars.min() < 3:
            few = int((e.nstars < 3).sum())
            warnings.append(advice.warn(
                f"{few} of the {len(e.nstars)} regions have fewer than 3 PSF stars",
                "a neighbour or a cosmic ray stays in a median of 1 or 2: lower threshold, "
                "or cut the image in fewer regions"))
        warnings += _psf_advice(e.stack, regions=True)
        return TaskResult(outputs=[_write_stack(destination, e, header)], steps=steps,
                          warnings=warnings,
                          data={"regions": len(e.nstars), "stars": int(e.nstars.sum()),
                                "fwhm": float(np.median(e.psf_fwhm))})


def _write_stack(path, e, header) -> Path:
    """The stack of PSFs, one plane a region, and the table of the regions' pixels."""
    import numpy as np
    from astropy.io import fits
    from astropy.table import Table

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sv = e.sv_par
    nx, ny = sv["lx"].size, sv["ly"].size
    column, row = np.tile(np.arange(nx), ny), np.repeat(np.arange(ny), nx)
    regions = Table({"region": np.arange(1, nx * ny + 1), "x1": sv["lx"][column] + 1,
                     "x2": sv["ux"][column], "y1": sv["ly"][row] + 1, "y2": sv["uy"][row],
                     "nstars": e.nstars, "fwhm": e.psf_fwhm})
    primary = fits.PrimaryHDU(e.stack, header=_psf_header(header, np.median(e.psf_fwhm),
                                                          e.nstars.sum()))
    primary.header.comments["PSFFWHM"] = "median FWHM of the PSFs, pixels"
    table = fits.table_to_hdu(regions)
    table.name = REGIONS
    fits.HDUList([primary, table]).writeto(path, overwrite=True)
    return path


# --------------------------------------------------------------------------- halo_smooth

class HaloSmoothParams(TaskParams):
    psf: Path = Field(..., description="The PSF, an image.",
                      json_schema_extra={"positional": True})
    output: Path = Field(..., description="The PSF smoothed.",
                         json_schema_extra={"positional": True})
    radius: int | None = Field(None, ge=1, description="Inside this radius from the peak "
                                                       "nothing is changed. Left out, a "
                                                       "quarter of the PSF's side.")
    r_width: int | None = Field(None, ge=1, description="The radial width of the median box "
                                                        "at the radius (half the radius when "
                                                        "left out).")
    r_exp: float = Field(2.0, description="How the radial width grows with the distance.")
    a_width: float = Field(22.5, gt=0, description="The angular width of the box at the "
                                                   "radius, degrees.")
    a_exp: float = Field(3.0, description="How the angular width grows with the distance.")
    pad: bool = Field(False, description="Pad the PSF with zeros to twice its side first.")
    normalize: bool = Field(False, description="Bring the PSF back to a total of 1, as "
                                               "XStarFinder does.")


@register
class HaloSmooth(Task[HaloSmoothParams]):
    """The PSF's halo smoothed with a median that widens outwards, as XPsf_Smooth does."""

    name = "halo_smooth"
    package = PACKAGE
    description = "A PSF's halo smoothed by a median that widens outwards."
    Params = HaloSmoothParams

    def plan(self, params: HaloSmoothParams) -> list[Step]:
        return [Step("smooth", f"beyond {params.radius or 'a quarter of the side'}",
                     why=WHY["halo"]),
                Step("write", str(params.output))]

    def execute(self, params: HaloSmoothParams) -> TaskResult:
        import numpy as np

        from ..core.starfinder import idl
        from ..core.starfinder import psf as sfpsf

        p = _read_array(params.psf)
        rad = params.radius or idl.iround(np.float32(min(p.shape)) / np.float32(4))
        rw = params.r_width or idl.iround(np.float32(rad) / np.float32(2))
        aw = np.float32(params.a_width) * np.float32(np.pi) / np.float32(180)
        out = sfpsf.halo_smooth(p, rad, pad_0=params.pad, r_width=rw, a_width=aw,
                                r_exp=np.float32(params.r_exp), a_exp=np.float32(params.a_exp))
        steps = self.plan(params)
        steps[0].measured = {"radius": rad, "radial width": rw}
        if params.normalize:
            out = _normalized(out)
        return TaskResult(outputs=[_write(params.output, out)], steps=steps,
                          data={"radius": int(rad)})


def _normalized(psf):
    """The PSF divided by its total, twice, as XStarFinder does after each step (the second
    takes out what single precision left)."""
    import numpy as np

    from ..core.starfinder import idl

    for _ in range(2):
        total = idl.total(psf)
        if not total > 0:
            advice.fail("the PSF's total is not positive", "nothing of the star is left in it")
        psf = (psf / total).astype(np.float32)
    return psf


# -------------------------------------------------------------------------- image_support

class ImageSupportParams(TaskParams):
    psf: Path = Field(..., description="The PSF, an image.",
                      json_schema_extra={"positional": True})
    output: Path = Field(..., description="The PSF with its support cut.",
                         json_schema_extra={"positional": True})
    radius: float | None = Field(None, gt=0, description="Pixels farther than this from the "
                                                         "peak are made zero.")
    threshold: float | None = Field(None, description="Only the part joined to the peak at "
                                                      "this value or above is kept.")
    normalize: bool = Field(False, description="Bring the PSF back to a total of 1, as "
                                               "XStarFinder does.")


@register
class ImageSupport(Task[ImageSupportParams]):
    """A PSF cut to a circle, or to what is joined to its peak, as XImage_Support does."""

    name = "image_support"
    package = PACKAGE
    description = "A PSF cut to a circle about its peak, or to what is joined to it."
    Params = ImageSupportParams

    def plan(self, params: ImageSupportParams) -> list[Step]:
        cuts = []
        if params.radius is not None:
            cuts.append(f"radius {params.radius:g}")
        if params.threshold is not None:
            cuts.append(f"above {params.threshold:g}")
        return [Step("support", ", ".join(cuts) or "whole", why=WHY["support"]),
                Step("write", str(params.output))]

    def execute(self, params: ImageSupportParams) -> TaskResult:
        import numpy as np

        from ..core.starfinder import psf as sfpsf

        if params.radius is None and params.threshold is None and not params.normalize:
            advice.fail("image_support has nothing to do",
                        "give --radius, --threshold or --normalize")
        p = _read_array(params.psf)
        if params.threshold is not None and params.threshold > float(p.max()):
            advice.fail(f"the threshold is above the PSF's peak, {float(p.max()):.4g}",
                        "give a lower --threshold")
        out = np.asarray(sfpsf.support(p, params.radius, params.threshold), np.float32)
        kept = int((out != 0).sum())
        if params.normalize:
            out = _normalized(out)
        steps = self.plan(params)
        steps[0].measured = {"pixels kept": f"{kept} of {p.size}"}
        return TaskResult(outputs=[_write(params.output, out)], steps=steps,
                          data={"pixels": kept})


# ------------------------------------------------------------------------ gauss_noise_std

class GaussNoiseStdParams(TaskParams):
    image: str = Field(..., description="The image.", json_schema_extra={"positional": True})
    output: Path | None = Field(None, description="The noise of each pixel, an image: the "
                                                  "Gaussian noise, with the photon noise "
                                                  "when the gain is given.")
    patch: int = Field(3, ge=3, description="The median box taken out first (stars and "
                                            "background).")
    n_std: float = Field(3.0, gt=0, description="Points beyond this many sigmas are "
                                                "dropped.")
    nterms: Literal[3, 4, 5, 6] = Field(3, description="The terms of the fit: the Gaussian "
                                                       "(3), with a constant (4), a slope "
                                                       "(5), a curvature (6).")
    gain: float | None = Field(None, gt=0, description="Electrons per ADU: the photon noise "
                                                       "of each pixel is added in quadrature.")
    nexp: int = Field(1, ge=1, description="Exposures the image was made of.")
    average: bool = Field(False, description="The image is the average of the exposures, "
                                             "not their sum.")


@register
class GaussNoiseStd(Task[GaussNoiseStdParams]):
    """The Gaussian noise of an image from its own histogram, as XNoise_StDev finds it."""

    name = "gauss_noise_std"
    package = PACKAGE
    description = "The Gaussian noise of an image, from its histogram."
    Params = GaussNoiseStdParams

    def plan(self, params: GaussNoiseStdParams) -> list[Step]:
        return [Step("fit", f"patch {params.patch}, {params.nterms} terms",
                     why=WHY["noise_fit"]),
                Step("write", str(params.output) if params.output else "nothing")]

    def execute(self, params: GaussNoiseStdParams) -> TaskResult:
        import numpy as np

        from ..core.starfinder import noise

        data, header, _ = _image(params.image)
        e = noise.gauss_noise_std(data, patch=params.patch, n_std=params.n_std,
                                  nterms=params.nterms)
        steps = self.plan(params)
        warnings = []
        if e.std < 0:
            advice.fail("the Gaussian fit to the histogram did not settle",
                        "try a larger patch, or nterms 4 to fit a constant under it")
        steps[0].measured = {"sigma": f"{e.std:.5g}", "mode": f"{e.mode:.4g}",
                             "bins": int(e.h.size)}
        outputs = []
        if params.output:
            std = np.float32(e.std)
            if params.gain:
                phn = noise.photon_noise(data, params.gain, params.nexp, params.average)
                noise_map = np.sqrt(phn * phn + std * std).astype(np.float32)
            else:
                noise_map = np.full(data.shape, std, np.float32)
            outputs.append(_write(params.output, noise_map, header))
        return TaskResult(outputs=outputs, steps=steps, warnings=warnings,
                          data={"sigma": e.std, "mode": e.mode})


# ------------------------------------------------------------------------ image_background

class ImageBackgroundParams(TaskParams):
    image: str = Field(..., description="The image.", json_schema_extra={"positional": True})
    output: Path = Field(..., description="The background, an image.",
                         json_schema_extra={"positional": True})
    step: int = Field(..., ge=3, description="The side of a box, in pixels (StarFinder takes "
                                             "9 FWHM).")
    sky_median: bool = Field(False, description="Median-filter the image with the box "
                                                "instead of taking each box's median.")
    cubic: bool = Field(True, description="Bicubic interpolation between the boxes (bilinear "
                                          "otherwise).")


@register
class ImageBackground(Task[ImageBackgroundParams]):
    """The background of a stellar field from the medians of boxes, interpolated."""

    name = "image_background"
    package = PACKAGE
    description = "The background of a stellar field, StarFinder's way."
    Params = ImageBackgroundParams

    def plan(self, params: ImageBackgroundParams) -> list[Step]:
        return [Step("background", f"boxes of {params.step} px", why=WHY["background"]),
                Step("write", str(params.output))]

    def execute(self, params: ImageBackgroundParams) -> TaskResult:
        import numpy as np

        from ..core.starfinder import search

        data, header, _ = _image(params.image)
        b = search.estimate_background(data, params.step, sky_median=params.sky_median,
                                       cubic=np.float32(-0.5) if params.cubic else None)
        steps = self.plan(params)
        steps[0].measured = {"level": f"{float(b.min()):.4g} to {float(b.max()):.4g}"}
        return TaskResult(outputs=[_write(params.output, b, header)], steps=steps,
                          data={"median": float(np.median(b))})


# ----------------------------------------------------------------------------- starfinder

class StarfinderParams(TaskParams):
    image: str = Field(..., description="The image.", json_schema_extra={"positional": True})
    psf: Path = Field(..., description="The PSF, an image (psf_extract makes it), or the "
                                       "PSFs of the field's regions (svpsf_extract).",
                      json_schema_extra={"positional": True})
    output: Path | None = Field(None, description="The stars: 1-based x, y, flux, their "
                                                  "errors and the correlation. Left out, this "
                                                  "run's directory, as obj.sf.ecsv.")
    threshold: str = Field("3,3", description="Detection thresholds, one search each, "
                                              "comma-separated.")
    rel_threshold: bool = Field(True, description="The thresholds are in noise sigmas "
                                                  "(absolute, in ADU above the background, "
                                                  "otherwise).")
    min_correlation: float = Field(0.7, ge=-1, le=1, description="A source is a star when it "
                                                                 "correlates with the PSF to "
                                                                 "this.")
    correl_mag: int = Field(2, ge=1, description="Sub-pixel offsets of the PSF in the "
                                                 "correlation, per pixel.")
    noise: Path | None = Field(None, description="The noise of each pixel, an image "
                                                 "(gauss_noise_std makes it). Left out, the "
                                                 "image's Gaussian noise, with the photon "
                                                 "noise when the gain is given.")
    gain: float | None = Field(None, gt=0, description="Electrons per ADU, for the photon "
                                                       "noise.")
    back_box: float = Field(9.0, ge=0, description="The background's boxes, in FWHMs of the "
                                                   "PSF (0: no background is estimated).")
    sky_median: bool = Field(False, description="The background by median filtering.")
    slant: bool = Field(True, description="Fit a slanting plane under the stars.")
    min_distance: float = Field(1.0, gt=0, description="Two stars closer than this, in "
                                                       "pixels, are one.")
    n_iter: int = Field(2, ge=1, description="Searches on the image less the stars found.")
    deblend: bool = Field(False, description="Split the stars that look like blends.")
    deblost: bool = Field(False, description="Look again for stars lost in the halo of "
                                             "brighter ones.")
    input: Path | None = Field(None, description="Stars known beforehand: 1-based x, y and "
                                                 "flux, fitted first.")
    fluxopt: bool = Field(False, description="With input: fit only the fluxes of its "
                                             "stars.")
    stars_image: Path | None = Field(None, description="Where to write the synthetic field of "
                                                       "the stars found.")
    residual: Path | None = Field(None, description="Where to write the image less the "
                                                    "stars and the background.")
    background_out: Path | None = Field(None, description="Where to write the background.")
    zmag: float = Field(25.0, description="The zero point of the magnitudes in the table.")


@register
class Starfinder(Task[StarfinderParams]):
    """The stars of a crowded field, found and fitted with its PSF, as XStarFinder does."""

    name = "starfinder"
    package = PACKAGE
    description = "The stars of a crowded field, found and fitted with a PSF."
    Params = StarfinderParams

    def plan(self, params: StarfinderParams) -> list[Step]:
        return [Step("noise", str(params.noise) if params.noise else "from the image",
                     why=WHY["sf_noise"]),
                Step("search", f"thresholds {params.threshold}, correlation "
                     f"{params.min_correlation:g}", why=WHY["sf_search"]),
                Step("iterate", f"{params.n_iter} time(s)", why=WHY["sf_iterate"]),
                Step("write", str(params.output or "obj.sf.ecsv in this run's directory"))]

    def execute(self, params: StarfinderParams) -> TaskResult:
        import math

        import numpy as np
        from astropy.table import Table

        from ..core import catalog, output, provenance
        from ..core.starfinder import arrays, idl, noise
        from ..core.starfinder import starfinder as sf

        data, header, bad = _image(params.image)
        psf, sv_par = _read_psf(params.psf, data.shape)
        for one in (psf if sv_par else [psf]):
            y0, x0 = np.unravel_index(one.argmax(), one.shape)
            if _upside_down(one) or min(y0, x0, one.shape[0] - 1 - y0,
                                        one.shape[1] - 1 - x0) < 2:
                advice.fail(f"'{params.psf}' has no star at its middle: it is upside down, or "
                            "its maximum is at its edge",
                            "make the PSF again with a smaller --psf-size, and look at it")
        if psf.shape[-2] > data.shape[0] or psf.shape[-1] > data.shape[1]:
            advice.fail("the PSF is larger than the image", "cut the PSF to a smaller side")
        thresholds = _thresholds(params.threshold)
        steps = self.plan(params)
        if params.noise:
            noise_std = _read_array(params.noise)
            if noise_std.shape != data.shape:
                advice.fail(f"the noise image is {noise_std.shape[1]} x {noise_std.shape[0]} "
                            f"and the image {data.shape[1]} x {data.shape[0]}",
                            "make the noise of this image (gauss_noise_std --output)")
            steps[0].measured = {"noise": str(params.noise)}
        else:
            e = noise.gauss_noise_std(data)
            if e.std < 0:
                advice.fail("the Gaussian fit to the image's histogram did not settle",
                            "give the noise as an image (--noise)")
            std = np.float32(e.std)
            if params.gain:
                phn = noise.photon_noise(data, params.gain)
                noise_std = np.sqrt(phn * phn + std * std).astype(np.float32)
            else:
                noise_std = np.full(data.shape, std, np.float32)
            steps[0].measured = {"Gaussian sigma": f"{e.std:.4g}",
                                 "photon noise": "yes" if params.gain else "no"}
        psf_fwhm = np.float32(np.median([arrays.fwhm(p, mag=3, cubic=True)
                                         for p in (psf if sv_par else [psf])]))
        back_box = idl.iround(np.float32(params.back_box) * psf_fwhm) \
            if params.back_box else None
        x_bad = y_bad = None
        if bad.any():
            y_bad, x_bad = np.nonzero(bad)
        kw = {}
        if params.input:
            xi, yi, fi = _positions(params.input, flux=True)
            kw = {"x_input": xi, "y_input": yi, "f_input": fi, "fluxopt": params.fluxopt}
        r = sf.starfinder(data, psf, thresholds, np.float32(params.min_correlation),
                          x_bad=x_bad, y_bad=y_bad, back_box=back_box, cubic=-0.5,
                          sky_median=params.sky_median, rel_threshold=params.rel_threshold,
                          pre_smooth=True, noise_std=noise_std, correl_mag=params.correl_mag,
                          no_slant=not params.slant, min_distance=params.min_distance,
                          deblend=params.deblend, deblost=params.deblost,
                          n_iter=params.n_iter, sv_par=sv_par, **kw)
        n = int(r.x.size)
        flux = np.asarray(r.f, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            positive = np.where(flux > 0, flux, 1.0)
            mag = np.where(flux > 0, params.zmag - 2.5 * np.log10(positive), np.nan)
            merr = np.where(flux > 0, 2.5 / math.log(10.0) * np.asarray(r.sigma_f) / positive,
                            np.nan)
        table = Table({"id": list(range(1, n + 1)), "x": np.asarray(r.x, float) + 1,
                       "y": np.asarray(r.y, float) + 1, "flux": flux,
                       "xerr": np.asarray(r.sigma_x, float),
                       "yerr": np.asarray(r.sigma_y, float),
                       "ferr": np.asarray(r.sigma_f, float), "mag": mag, "merr": merr,
                       "correlation": np.asarray(r.c, float)})
        destination = params.output or output.named_for(params.image, ".sf.ecsv")
        catalog.write(table, destination, harwood_image=str(params.image),
                      harwood_psf=str(params.psf), harwood_zmag=params.zmag,
                      harwood_correlation="-1: a star split from a blend (deblend)",
                      harwood_call=provenance.current_stamp() or "")
        outputs = [destination]
        if params.stars_image:
            outputs.append(_write(params.stars_image, r.stars, header))
        if params.residual:
            outputs.append(_write(params.residual, data - r.stars - r.background, header))
        if params.background_out:
            outputs.append(_write(params.background_out, r.background, header))
        steps[1].measured = {"stars": n, "presumed": int(r.n_presumed),
                             "FWHM of the PSF": f"{float(psf_fwhm):.3f} px"}
        if sv_par:
            steps[1].measured["PSFs over the field"] = int(psf.shape[0])
        if params.deblend:
            steps[2].measured = {"split from blends": int((np.asarray(r.c) == -1).sum())}
        warnings = []
        if n == 0:
            warnings.append(advice.warn("no star was found",
                                        "lower the threshold or min_correlation, or check "
                                        "that the PSF is of this image"))
        return TaskResult(outputs=outputs, steps=steps, warnings=warnings,
                          data={"stars": n, "fwhm": float(psf_fwhm)})


# ---------------------------------------------------------------------------- image_model

class ImageModelParams(TaskParams):
    stars: Path = Field(..., description="The stars: 1-based x, y and flux.",
                        json_schema_extra={"positional": True})
    psf: Path = Field(..., description="The PSF, an image, or the PSFs of the field's "
                                       "regions (svpsf_extract).",
                      json_schema_extra={"positional": True})
    output: Path = Field(..., description="The synthetic field.",
                         json_schema_extra={"positional": True})
    like: str | None = Field(None, description="An image whose size (and header) the field "
                                               "takes.")
    ncols: int | None = Field(None, ge=1, description="Columns of the field, without --like.")
    nlines: int | None = Field(None, ge=1, description="Lines of the field, without --like.")
    background: Path | None = Field(None, description="A background added to the field.")


@register
class ImageModel(Task[ImageModelParams]):
    """A synthetic stellar field: each star the PSF shifted to its place and scaled."""

    name = "image_model"
    package = PACKAGE
    description = "A synthetic stellar field from a list of stars and a PSF."
    Params = ImageModelParams

    def plan(self, params: ImageModelParams) -> list[Step]:
        return [Step("model", str(params.stars), why=WHY["model"]),
                Step("write", str(params.output))]

    def execute(self, params: ImageModelParams) -> TaskResult:
        from ..core.starfinder import model

        x, y, f = _positions(params.stars, flux=True)
        header = None
        if params.like:
            data, header, _ = _image(params.like)
            nlines, ncols = data.shape
        elif params.ncols and params.nlines:
            ncols, nlines = params.ncols, params.nlines
        else:
            advice.fail("the field has no size", "give --like an image, or --ncols and "
                                                 "--nlines")
        psf, sv_par = _read_psf(params.psf, (nlines, ncols))
        out = model.image_model(x, y, f, ncols, nlines, psf, **(sv_par or {}))
        if params.background:
            back = _read_array(params.background)
            if back.shape != out.shape:
                advice.fail("the background is not of the field's size",
                            "give one of the same size")
            out = out + back
        steps = self.plan(params)
        steps[0].measured = {"stars": int(x.size), "size": f"{ncols} x {nlines}"}
        return TaskResult(outputs=[_write(params.output, out, header)], steps=steps,
                          data={"stars": int(x.size)})


# ---------------------------------------------------------------------------- replace_pix

class ReplacePixParams(TaskParams):
    image: str = Field(..., description="The image.", json_schema_extra={"positional": True})
    output: Path = Field(..., description="The image with the bad pixels replaced.",
                         json_schema_extra={"positional": True})
    pixels: Path | None = Field(None, description="The bad pixels: 1-based x, y. Left out, "
                                                  "those the DQ flags and those not finite.")
    mask: Path | None = Field(None, description="Or a mask image: its pixels other than 0 are "
                                                "bad.")
    boxsize: int = Field(3, ge=3, description="The box whose good pixels' median replaces a "
                                              "bad one.")
    ngood_min: int = Field(3, ge=1, description="Good pixels the box must hold: it widens "
                                                "by 2 until it does (5 times at most).")


@register
class ReplacePix(Task[ReplacePixParams]):
    """Bad pixels replaced with the median of the good ones about them, as XReplace_Pix."""

    name = "replace_pix"
    package = PACKAGE
    description = "Bad pixels replaced by the median of the good ones about them."
    Params = ReplacePixParams

    def plan(self, params: ReplacePixParams) -> list[Step]:
        return [Step("replace", f"box {params.boxsize}", why=WHY["replace"]),
                Step("write", str(params.output))]

    def execute(self, params: ReplacePixParams) -> TaskResult:
        import numpy as np

        from ..core import mef
        from ..core.starfinder import arrays, idl

        data, header, _, quality = mef.load(params.image)
        data = np.asarray(data, np.float32)
        if params.pixels:
            xb, yb = _positions(params.pixels)
            xb, yb = idl.iround(xb), idl.iround(yb)
        elif params.mask:
            m = _read_array(params.mask)
            if m.shape != data.shape:
                advice.fail("the mask is not of the image's size", "give one of the same size")
            yb, xb = np.nonzero(m != 0)
        else:
            yb, xb = np.nonzero((quality != 0) | ~np.isfinite(data))
        xb, yb = np.atleast_1d(xb), np.atleast_1d(yb)
        ny, nx = data.shape
        inside = (xb >= 0) & (xb < nx) & (yb >= 0) & (yb < ny)
        xb, yb = xb[inside], yb[inside]
        work = np.where(np.isfinite(data), data, np.float32(0))
        out = arrays.replace_pix(work, xb, yb, boxsize=params.boxsize,
                                 ngood_min=params.ngood_min) if xb.size else work
        steps = self.plan(params)
        steps[0].measured = {"pixels": int(xb.size)}
        return TaskResult(outputs=[_write(params.output, out, header)], steps=steps,
                          data={"replaced": int(xb.size)})


# -------------------------------------------------------------------------- compare_lists

class CompareListsParams(TaskParams):
    list1: Path = Field(..., description="The first list: 1-based x, y.",
                        json_schema_extra={"positional": True})
    list2: Path = Field(..., description="The second list.",
                        json_schema_extra={"positional": True})
    output: Path | None = Field(None, description="The pairs: each star of the first list "
                                                  "with its partner in the second. Left out, "
                                                  "this run's directory.")
    max_distance: float = Field(1.0, gt=0, description="The farthest a partner may be, in "
                                                       "pixels.")


@register
class CompareLists(Task[CompareListsParams]):
    """Two lists of stars paired, each star of the first with the nearest of the second."""

    name = "compare_lists"
    package = PACKAGE
    description = "Two lists of stars paired by distance."
    Params = CompareListsParams

    def plan(self, params: CompareListsParams) -> list[Step]:
        return [Step("pair", f"within {params.max_distance:g} px", why=WHY["pair"]),
                Step("write", str(params.output or "pairs.ecsv in this run's directory"))]

    def execute(self, params: CompareListsParams) -> TaskResult:
        import numpy as np
        from astropy.table import Table

        from ..core import catalog, output
        from ..core.starfinder import lists

        x1, y1 = _positions(params.list1)
        x2, y2 = _positions(params.list2)
        c = lists.compare_lists(x1, y1, x2, y2, max_distance=np.float32(params.max_distance))
        table = Table({"id1": c.sub1c + 1, "id2": c.sub2c + 1,
                       "x1": np.asarray(c.x1c, float) + 1, "y1": np.asarray(c.y1c, float) + 1,
                       "x2": np.asarray(c.x2c, float) + 1, "y2": np.asarray(c.y2c, float) + 1,
                       "dx": np.asarray(c.x2c, float) - np.asarray(c.x1c, float),
                       "dy": np.asarray(c.y2c, float) - np.asarray(c.y1c, float)})
        t1, t2 = catalog.read(params.list1), catalog.read(params.list2)
        f1, f2 = _flux_column(t1), _flux_column(t2)
        if f1 and f2:           # what XCompare_Lists' colour-magnitude diagram is made of
            table["flux1"] = np.asarray(t1[f1], float)[c.sub1c]
            table["flux2"] = np.asarray(t2[f2], float)[c.sub2c]
        destination = params.output or output.named_for(str(params.list1), ".pairs.ecsv")
        catalog.write(table, destination, harwood_list1=str(params.list1),
                      harwood_list2=str(params.list2))
        n = int(c.sub1c.size)
        steps = self.plan(params)
        steps[0].measured = {"pairs": n, "alone in the first": x1.size - n,
                             "alone in the second": x2.size - n}
        data = {"pairs": n}
        if n:
            data["dx"] = float(np.mean(table["dx"]))
            data["dy"] = float(np.mean(table["dy"]))
        return TaskResult(outputs=[destination], steps=steps, data=data)


# ---------------------------------------------------------------------------- match_coord

class MatchCoordParams(TaskParams):
    list1: Path = Field(..., description="The reference list: 1-based x, y.",
                        json_schema_extra={"positional": True})
    list2: Path = Field(..., description="The list to bring onto the reference's frame.",
                        json_schema_extra={"positional": True})
    refstars: Path = Field(..., description="Two or more stars seen in both, at their place "
                                            "in the reference (1-based x, y).",
                           json_schema_extra={"positional": True})
    output: Path | None = Field(None, description="List 2 in the reference's frame. Left "
                                                  "out, this run's directory.")
    xshift: float = Field(0.0, description="A first guess of the shift of list 2, x.")
    yshift: float = Field(0.0, description="A first guess of the shift of list 2, y.")
    angle: float = Field(0.0, description="A first guess of the rotation, degrees.")


@register
class MatchCoord(Task[MatchCoordParams]):
    """A list of stars brought onto another's frame by a rotation and a shift."""

    name = "match_coord"
    package = PACKAGE
    description = "A list of stars brought onto another's frame, rotated and shifted."
    Params = MatchCoordParams

    def plan(self, params: MatchCoordParams) -> list[Step]:
        return [Step("fit", f"from {params.refstars}", why=WHY["match"]),
                Step("write", str(params.output or "matched.ecsv in this run's directory"))]

    def execute(self, params: MatchCoordParams) -> TaskResult:
        import numpy as np

        from ..core import catalog, output
        from ..core.starfinder import lists

        x1, y1 = _positions(params.list1)
        x2, y2 = _positions(params.list2)
        xr, yr = _positions(params.refstars)
        if xr.size < 2:
            advice.fail("match_coord needs two reference stars at least",
                        "give two or more stars seen in both lists")
        origin0 = (np.float32(params.xshift), np.float32(params.yshift))
        x2rt, y2rt, origin, angle = lists.match_coord(
            x1, y1, x2, y2, xr, yr, origin_0=origin0,
            angle_0=np.float32(np.deg2rad(params.angle)))
        if x2rt is None:
            advice.fail("the rotation and shift could not be found",
                        "the reference stars are too near one another, or the first guess "
                        "too far: give reference stars far apart, or a guess")
        table = catalog.read(params.list2)
        names = {n.lower(): n for n in table.colnames}
        table[names.get("x", "x")] = np.asarray(x2rt, float) + 1
        table[names.get("y", "y")] = np.asarray(y2rt, float) + 1
        destination = params.output or output.named_for(str(params.list2), ".matched.ecsv")
        degrees = float(np.rad2deg(angle))
        catalog.write(table, destination, harwood_origin=[float(origin[0]), float(origin[1])],
                      harwood_angle_deg=degrees)
        steps = self.plan(params)
        steps[0].measured = {"origin": f"{float(origin[0]):.4f}, {float(origin[1]):.4f}",
                             "angle": f"{degrees:.5f} deg"}
        return TaskResult(outputs=[destination], steps=steps,
                          data={"xorigin": float(origin[0]), "yorigin": float(origin[1]),
                                "angle": degrees})


# ---------------------------------------------------------------------------- xstarfinder

class XstarfinderParams(TaskParams):
    image: str = Field(..., description="The image.", json_schema_extra={"positional": True})
    psf: Path | None = Field(None, description="A PSF to start with, an image. Left out, the "
                                               "window makes it.")
    stars: Path | None = Field(None, description="The stars that make the PSF, 1-based x, y, "
                                                 "to start with; clicks add to them.")
    output: Path | None = Field(None, description="The folder of the results. Left out, "
                                                  "output/hrwd_xstarfinder_<date>.")


@register
class Xstarfinder(Task[XstarfinderParams]):
    """XStarFinder: StarFinder's steps on one image, in a tab of the window."""

    name = "xstarfinder"
    package = PACKAGE
    description = "StarFinder's window: the PSF, the stars and their residual, by clicks."
    Params = XstarfinderParams
    needs_window = True

    def plan(self, params: XstarfinderParams) -> list[Step]:
        return [Step("read", params.image),
                Step("open", "the noise, the PSF, the stars, the comparison of lists",
                     why=WHY["window"])]

    def execute(self, params: XstarfinderParams) -> TaskResult:
        from ..core import display, output
        from ..core.starfinder.session import Session

        if not Path(params.image).is_file():
            advice.fail(f"'{params.image}' does not exist", "give a FITS image",
                        FileNotFoundError)
        folder = params.output or output.free_name(self.name)
        session = Session(Path(params.image), Path(folder))
        session.pixels()                        # what cannot be read is said now
        if params.psf:
            _read_psf(params.psf, session.pixels().shape)
        screen = display.get()
        if getattr(screen, "window", None) is None:
            advice.fail("xstarfinder is a window, and there is no screen here",
                        "run its steps as tasks: psf_extract, starfinder")
        from ..viewer.xstarfinder_panel import run

        run(screen.window, session, psf=params.psf, stars=params.stars)
        return TaskResult(steps=self.plan(params), data={"results": str(folder)})
