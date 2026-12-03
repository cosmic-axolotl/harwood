"""starfinder -- StarFinder (Diolaiti et al. 2000), PSF fitting in crowded stellar fields.

StarFinder is not IRAF: it is IDL code by E. Diolaiti and L. Schreiber (INAF, Bologna),
written for adaptive optics images and good for any field where the stars crowd, with its
window, XStarFinder. harwood carries it with its routines' names, ported routine by routine
in core/starfinder/ and held to the IDL code run in GDL (tests/test_starfinder_gdl.py).

Each task is a step of XStarFinder's: the PSF from the image (psf_extract, then halo_smooth),
the noise (gauss_noise_std), the stars (starfinder), and the tools around them
(image_background, image_model, replace_pix, compare_lists, match_coord), with the window's
defaults. Coordinates in and out are 1-based, as IRAF's and DS9's: StarFinder's are 0-based,
and the tasks convert.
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
    """The image, its header and its bad pixels: those the DQ flags and those that are not
    finite (their values replaced by replace_pix, which StarFinder needs)."""
    import numpy as np

    from ..core import mef
    from ..core.starfinder import arrays

    data, header, _, quality = mef.load(path)
    data = np.asarray(data, np.float32)
    bad = np.asarray(quality != 0) | ~np.isfinite(data)
    if (~np.isfinite(data)).any():
        yb, xb = np.nonzero(~np.isfinite(data))
        work = np.where(np.isfinite(data), data, np.float32(0))
        data = arrays.replace_pix(work, xb, yb)
    return data, header, bad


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


def _positions(path, flux: bool = False):
    """1-based x, y (and the flux) of a catalogue -> 0-based arrays."""
    import numpy as np

    from ..core import catalog

    table = catalog.read(path)
    x, y = catalog.coordinates(table, path)
    out = [np.asarray(x, np.float32) - 1, np.asarray(y, np.float32) - 1]
    if flux:
        names = {n.lower(): n for n in table.colnames}
        name = next((names[k] for k in ("flux", "f", "col3") if k in names), None)
        if name is None:
            advice.fail(f"'{path}' has no flux column", "name it flux")
        out.append(np.asarray(table[name], np.float32))
    return out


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
                Step("background", f"boxes of {params.back_box:g} FWHM",
                     why=WHY["psf_background"]),
                Step("combine", f"{params.combine}, {params.psf_size} px",
                     why=WHY["psf_combine"]),
                Step("saturated", "none" if params.upper_level is None
                     else f"at {params.upper_level:g} and above", why=WHY["psf_saturated"]),
                Step("write", str(params.output or "obj.psf.fits in this run's directory"))]

    def execute(self, params: PsfExtractParams) -> TaskResult:
        import numpy as np

        from ..core import output
        from ..core.starfinder import lists, search
        from ..core.starfinder import psf as sfpsf

        if params.psf_size is None:
            advice.fail("psf_extract needs the side of the PSF",
                        "give --psf-size, in pixels: some 10 to 20 FWHM of the stars")
        data, header, _ = _image(params.image)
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
        e = sfpsf.psf_extract(x, y, data, params.psf_size, x2, y2,
                              n_fwhm_back=np.float32(params.back_box),
                              n_fwhm_fit=np.float32(params.n_fwhm_fit), upper_level=upper,
                              rad_norm=(np.float32(params.norm_rad) if params.norm_rad
                                        else None),
                              avgtype=AVGTYPE[params.combine],
                              n_fwhm_match=np.float32(params.n_fwhm_match),
                              n_width=np.float32(params.n_width), mag_fac=params.mag_fac)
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
        return TaskResult(outputs=[_write(params.output, out)], steps=steps,
                          data={"radius": int(rad)})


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
    psf: Path = Field(..., description="The PSF, an image (psf_extract makes it).",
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
        psf = _read_array(params.psf)
        if psf.shape[0] > data.shape[0] or psf.shape[1] > data.shape[1]:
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
        psf_fwhm = arrays.fwhm(psf, mag=3, cubic=True)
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
                          n_iter=params.n_iter, **kw)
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
    psf: Path = Field(..., description="The PSF, an image.",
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
        psf = _read_array(params.psf)
        header = None
        if params.like:
            data, header, _ = _image(params.like)
            nlines, ncols = data.shape
        elif params.ncols and params.nlines:
            ncols, nlines = params.ncols, params.nlines
        else:
            advice.fail("the field has no size", "give --like an image, or --ncols and "
                                                 "--nlines")
        out = model.image_model(x, y, f, ncols, nlines, psf)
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
