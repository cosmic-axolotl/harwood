"""rv -- IRAF's radial velocity package (noao.rv).

harwood carries its rvidlines: velocities from lines marked by hand in a spectrum,
an older fork of identify that fits a redshift instead of a dispersion, matches a
line list at that redshift, and logs each line's velocity with the heliocentric
correction of the header. The computation is core/rvidlines.py, held to IRAF 2.18's
character for character. rvreidlines finds those lines again in other spectra
(core/rvreidlines.py), and fxcor measures velocities by Fourier cross-correlation
against templates (core/fxcor.py), in batch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult

WHY = {
    "mark": "Each line marked by hand (m), centred on the data (a weighted centroid, "
            "or a Gaussian for gemission and gabsorption), and given its rest "
            "wavelength: typed, or the line list's nearest.",
    "velocity": "z = (observed - rest) / rest for each line, their mean weighted by "
                "the lines' weights; Vobs = c z, its error the rms over sqrt(n - 1).",
    "helio": "The Earth's rotation, its orbit and the barycentre's motion toward the "
             "star (DATE-OBS, UT, RA, DEC, EPOCH, at the observatory) added: Vhelio.",
    "record": "The lines and the redshift to database/id<image>, and the table of "
              "lines and velocities to the log file.",
    "reidentify": (
        'Each line identified in the reference moved by the shift (or by the '
        "commonest difference between its lines and the new spectrum's peaks), "
        "centred, and the redshift fitted to the lines found -- the reference's "
        "other lines or apertures first, then each image's."),
    "fxcor_read": "Each spectrum on a log-wavelength axis (a linear one resampled with "
                  "rv.interp), the object or the template rebinned onto the other's "
                  "step, and the continuum (continpars) fitted and subtracted.",
    "fxcor_correlate": "Both tapered by a cosine bell (apodize), centred in a power of "
                       "two and normalized; their Fourier transforms multiplied, "
                       "filtered if asked (filtpars) and transformed back: the "
                       "cross-correlation, in lags of one pixel.",
    "fxcor_fit": "The highest peak in the window fitted (a Gaussian, a Lorentzian, a "
                 "parabola or center1d) above height; its centre is the shift, its "
                 "error Tonry & Davis' from the correlation's antisymmetric part.",
    "fxcor_velocity": "The shift to a velocity on the log axis; the template's VHELIO "
                      "and both headers' corrections (DATE-OBS, UT, EXPTIME, RA, DEC, "
                      "EPOCH, the observatory) make it observed and heliocentric.",
    "fxcor_record": "A line a correlation to <output>.txt and, with verbose long, the "
                    "fit's description to <output>.log; with imupdate, HJD, MJD-OBS, "
                    "VOBS and VHELIO into the object's header.",
}


class RvidlinesParams(TaskParams):
    images: list[str] = Field(..., description="Spectra: one-dimensional, multispec, or "
                                               "two-dimensional (a line or column summed).",
                              json_schema_extra={"positional": True})
    section: str = Field("middle line", description="Which part of a 2-D image: 'middle "
                                                    "line', 'column 50', '[*,20]'.")
    database: str = Field("database", description="Directory of the feature records.")
    coordlist: str = Field("", description="Rest wavelengths, a line each with its name.")
    nsum: str = Field("10", description="Lines (or columns) of a 2-D image summed.")
    match: float = Field(10.0, description="How near, at rest, a line list's line must "
                                           "be to be matched (user units).")
    maxfeatures: int = Field(50, description="Most lines found by l and y.")
    zwidth: float = Field(100.0, description="Width of the zoomed graph (user units).")
    ftype: Literal["emission", "absorption", "gemission", "gabsorption"] = Field(
        "absorption", description="Line type: centroid of emission or absorption, or a "
                                  "Gaussian (gemission, gabsorption).")
    fwidth: float = Field(4.0, description="Line width in pixels, for the centring.")
    cradius: float = Field(5.0, description="How far the centre may move, pixels.")
    threshold: float = Field(0.0, ge=0, description="Least data range for centring.")
    minsep: float = Field(2.0, ge=0, description="Least separation of two lines, pixels.")
    logfile: str = Field("logfile", description="Log of lines and velocities ('' for none).")
    autowrite: bool = Field(False, description="Write the log and the database without "
                                               "asking.")
    observatory: str = Field("kpno", description="Observatory, when the image's OBSERVAT "
                                                 "does not say.")
    keywpars: str = Field("", description="Header keywords other than DATE-OBS, UT, RA, "
                                          "DEC and EPOCH: 'ut=UTSTART ra=OBJRA'.")
    cursor: str = Field("", description="The keys from a file (IRAF's cursor file, "
                                        "'x y 1 key' a line) instead of the window.")
    answers: str = Field("", description="With --cursor: what the questions read, a "
                                         "line each.")


def _keywords(text: str, names=("date_obs", "ut", "ra", "dec", "epoch")) -> dict[str, str]:
    out = {}
    for word in text.split():
        if "=" not in word:
            advice.fail(f"keywpars entry '{word}' is not name=KEYWORD",
                        "write them as 'date_obs=DATE ut=UTSTART'")
        name, value = word.split("=", 1)
        if name not in names:
            advice.fail(f"keywpars has no '{name}'",
                        "the names are " + ", ".join(names))
        out[name] = value
    return out


@register
class Rvidlines(Task[RvidlinesParams]):
    """IRAF's rvidlines (noao.rv): radial velocities from lines identified by hand, the
    heliocentric correction from the header. Every key, colon command, the log and the
    database records identical to IRAF 2.18's on 21 sessions, and its graph to the
    metacode. Not ported: :image (another image in the same session) and a
    dispersion fit read from an identify record (rvidlines never fits one)."""

    name = "rvidlines"
    package = "rv"
    description = "Radial velocities from lines marked by hand (IRAF's rvidlines)."
    Params = RvidlinesParams

    def plan(self, params: RvidlinesParams) -> list[Step]:
        return [Step("mark", params.ftype, why=WHY["mark"]),
                Step("velocity", params.coordlist or "typed", why=WHY["velocity"]),
                Step("helio", params.observatory, why=WHY["helio"]),
                Step("record", f"{params.database}, {params.logfile or 'no log'}",
                     why=WHY["record"])]

    def execute(self, params: RvidlinesParams) -> TaskResult:
        from ..core import images, rvidlines

        keywords = _keywords(params.keywpars)
        if params.cursor and not Path(params.cursor).is_file():
            advice.fail(f"cursor file '{params.cursor}' does not exist",
                        "write one key a line, 'x y 1 key', or leave --cursor out for "
                        "the window", FileNotFoundError)
        names = [str(s) for s in images.expand(params.images)] \
            if not any(n.endswith("]") for n in params.images) else list(params.images)
        rows, text, warnings = [], "", []
        for name in names:
            try:
                source = rvidlines.Source(name, params.section, params.nsum)
            except (rvidlines.RvidlinesError, OSError, ValueError) as error:
                warnings.append(advice.warn(f"{name}: {error}",
                                            "check the name and the section"))
                continue
            session = rvidlines.RvidlinesSession(
                source, coordlist=params.coordlist, database=params.database,
                match=params.match, maxfeatures=params.maxfeatures, zwidth=params.zwidth,
                ftype=params.ftype, fwidth=params.fwidth, cradius=params.cradius,
                threshold=params.threshold, minsep=params.minsep,
                logfile=params.logfile, autowrite=params.autowrite,
                observatory=params.observatory, keywords=keywords)
            if params.cursor:
                answers = Path(params.answers).read_text(encoding="utf-8") \
                    if params.answers else ""
                session.run_commands(Path(params.cursor).read_text(encoding="utf-8"),
                                     answers)
            else:
                from ..viewer import rvidlines_panel

                rvidlines_panel.run(session, title=f"rvidlines · {source.image}")
            text += session.stdout
            warnings += [advice.warn(line.removeprefix("Warning: "),
                                     "check the header's keywords, the observatory and "
                                     "the database")
                         for line in session.stderr.splitlines() if line.strip()]
            rows.append({"image": source.image, "section": session.section,
                         "lines": len(session.features),
                         "z": session.redshift or None,
                         "z_rms": session.rmsred or None,
                         "vobs": session.redshift * rvidlines.VLIGHT or None,
                         "zhelio": session.zhelio or None,
                         "features": [{"pixel": f.pix, "observed": f.fit,
                                       "rest": None if rvidlines.is_indef(f.user)
                                       else f.user, "weight": f.wts, "label": f.label}
                                      for f in session.features]})
        outputs = [Path(params.logfile)] if params.logfile and Path(params.logfile).exists() \
            else []
        database = Path(params.database)
        outputs += sorted(p for p in database.glob("id*")) if database.is_dir() else []
        return TaskResult(outputs=outputs, steps=self.plan(params),
                          data={"spectra": rows, "text": text.splitlines()},
                          warnings=warnings)


# ------------------------------------------------------------------------ rvreidlines


class RvreidlinesParams(TaskParams):
    reference: str = Field(..., description="The spectrum identified with rvidlines.",
                           json_schema_extra={"positional": True})
    images: list[str] = Field(..., description="Spectra to reidentify.",
                              json_schema_extra={"positional": True})
    section: str = Field("middle line", description="Which part of a 2-D image.")
    newaps: bool = Field(True, description="Reidentify apertures not in the reference.")
    override: bool = Field(False, description="Replace records already in the database.")
    trace: bool = Field(False, description="Trace a 2-D reference line to line, each "
                                           "from the last.")
    step: str = Field("10", description="Step in lines or columns when tracing.")
    nsum: str = Field("10", description="Lines (or columns) of a 2-D image summed.")
    shift: str = Field("0.", description="Shift added to the reference features (user "
                                         "units); INDEF finds it.")
    nlost: int = Field(0, ge=0, description="Features that may be lost in a trace.")
    cradius: float = Field(5.0, description="How far the centre may move, pixels.")
    threshold: float = Field(10.0, ge=0, description="Least data range for centring.")
    addfeatures: bool = Field(False, description="Add lines from the line list.")
    coordlist: str = Field("", description="Rest wavelengths, a line each with its name.")
    match: float = Field(10.0, description="Matching limit, at rest, in user units.")
    maxfeatures: int = Field(50, description="Most lines added or used for the shift.")
    minsep: float = Field(2.0, ge=0, description="Least separation of two lines, pixels.")
    database: str = Field("database", description="Directory of the feature records.")
    logfiles: list[str] = Field(["logfile"], description="Log files ('' for none).")
    verbose: bool = Field(False, description="Print the log to the terminal too.")
    zwidth: float = Field(100.0, description="rvidlines' zwidth (kept with the record).")
    ftype: Literal["emission", "absorption", "gemission", "gabsorption"] = Field(
        "absorption", description="rvidlines' line type, for lines added from the list.")
    fwidth: float = Field(4.0, description="rvidlines' line width, pixels.")
    observatory: str = Field("kpno", description="Observatory, when the image's OBSERVAT "
                                                 "does not say.")
    keywpars: str = Field("", description="Header keywords other than DATE-OBS, UT, RA, "
                                          "DEC and EPOCH: 'ut=UTSTART ra=OBJRA'.")


@register
class Rvreidlines(Task[RvreidlinesParams]):
    """IRAF's rvreidlines (noao.rv): rvidlines' lines found again in other spectra, a
    redshift each, in batch (IRAF's interactive=no)."""

    name = "rvreidlines"
    package = "rv"
    description = "Reidentify the lines of rvidlines in other spectra (IRAF's rvreidlines)."
    Params = RvreidlinesParams

    def plan(self, params: RvreidlinesParams) -> list[Step]:
        return [Step("reidentify", f"{params.reference} -> {len(params.images)} spectra",
                     why=WHY["reidentify"]),
                Step("record", f"{params.database}, {' '.join(params.logfiles) or 'no log'}",
                     why=WHY["record"])]

    def execute(self, params: RvreidlinesParams) -> TaskResult:
        import getpass
        import platform

        from ..core import images, rvreidlines

        p = params
        keywords = _keywords(p.keywpars)
        names = [str(s) for s in images.expand(p.images)] \
            if not any(n.endswith("]") for n in p.images) else list(p.images)
        logs = [f for item in p.logfiles for f in item.replace(",", " ").split()]
        sysid = f"harwood {getpass.getuser()}@{platform.node()}"
        try:
            run = rvreidlines.Reidlines(
                section=p.section, nsum=p.nsum, newaps=p.newaps, override=p.override,
                trace=p.trace, step=p.step, shift=p.shift, nlost=p.nlost,
                cradius=p.cradius, threshold=p.threshold, addfeatures=p.addfeatures,
                coordlist=p.coordlist, match=p.match, maxfeatures=p.maxfeatures,
                minsep=p.minsep, database=p.database, logfiles=logs, verbose=p.verbose,
                zwidth=p.zwidth, ftype=p.ftype, fwidth=p.fwidth,
                observatory=p.observatory, keywords=keywords, sysid=sysid)
            out, err = run.run(p.reference, names)
        except rvreidlines.RvidlinesError as error:
            advice.fail(str(error), "check the reference's record in the database and "
                                    "the step, shift and nsum parameters")
        warnings = [advice.warn(line.removeprefix("Warning: "),
                                "check the header's keywords, the observatory and the "
                                "database")
                    for line in err.splitlines() if line.strip()]
        outputs = [Path(f) for f in logs if Path(f).exists()]
        database = Path(p.database)
        outputs += sorted(database.glob("id*")) if database.is_dir() else []
        return TaskResult(outputs=outputs, steps=self.plan(params), stdout=out.splitlines(),
                          warnings=warnings)


# ------------------------------------------------------------------------ fxcor

FXCOR_KEYWORDS = ("ra", "dec", "ut", "utmiddle", "exptime", "epoch", "date_obs", "hjd",
                  "mjd_obs", "vobs", "vrel", "vhelio", "vlsr", "vsun")


class FxcorParams(TaskParams):
    objects: list[str] = Field(..., description="Object spectra.",
                               json_schema_extra={"positional": True})
    templates: list[str] = Field(..., description="Template spectra, of known "
                                                  "heliocentric velocity (VHELIO).",
                                 json_schema_extra={"positional": True})
    apertures: str = Field("*", description="Apertures of a multispec object: '*', "
                                            "'1,3', '2-5'.")
    continuum: Literal["both", "object", "template", "none"] = Field(
        "both", description="Whose continuum is fitted and subtracted.")
    filter: Literal["none", "both", "object", "template"] = Field(
        "none", description="Whose Fourier transform is filtered (filtpars).")
    rebin: Literal["smallest", "largest", "object", "template"] = Field(
        "smallest", description="Whose step both spectra take: the smaller or larger "
                                "step, the object's or the template's.")
    pixcorr: bool = Field(False, description="Correlate pixels, ignoring the "
                                             "dispersion (no velocities).")
    osample: str = Field("*", description="Object regions correlated: '*', "
                                          "'4850-5100', 'p50-600' in pixels.")
    rsample: str = Field("*", description="Template regions correlated, as osample.")
    apodize: float = Field(0.2, ge=0, le=0.5, description="Fraction of each end "
                                                          "tapered by a cosine bell.")
    function: Literal["gaussian", "lorentzian", "parabola", "center1d"] = Field(
        "gaussian", description="What is fitted to the peak.")
    width: float | None = Field(None, description="Points fitted. Empty is IRAF's "
                                                  "INDEF: from height.")
    height: float = Field(0.0, description="The fit takes the points above this "
                                           "correlation (or fraction, with peak).")
    peak: bool = Field(False, description="height is a fraction of the peak.")
    minwidth: float = Field(3.0, description="Fewest points fitted.")
    maxwidth: float = Field(21.0, description="Most points fitted.")
    weights: float = Field(1.0, ge=0, description="Exponent of the fit's weights; 0 "
                                                  "weighs all alike.")
    background: float | None = Field(0.0, description="Fixed background of the fit. "
                                                      "Empty is IRAF's INDEF: fitted.")
    window: float | None = Field(None, description="Half-width of the peak's search, "
                                                   "km/s (pixels without dispersion). "
                                                   "Empty is INDEF: 20 lags.")
    wincenter: float | None = Field(None, description="Centre of the search, km/s. "
                                                      "Empty is INDEF: the highest peak.")
    output: str = Field("", description="Root of <output>.txt and <output>.log; "
                                        "STDOUT prints the table.")
    verbose: Literal["long", "short", "nolog", "nogki", "txtonly", "stxtonly"] = Field(
        "long", description="long: table and log; short: the short table; nolog, "
                            "txtonly: the table alone.")
    imupdate: bool = Field(False, description="Write HJD, MJD-OBS, VOBS and VHELIO "
                                              "into the object's header.")
    c_sample: str = Field("*", description="continpars: points of the continuum fit.")
    c_function: Literal["spline3", "legendre", "chebyshev", "spline1"] = Field(
        "spline3", description="continpars: function of the continuum fit.")
    c_naverage: int = Field(1, description="continpars: points averaged in the sample.")
    c_order: int = Field(1, ge=1, description="continpars: order (pieces) of the fit.")
    c_replace: bool = Field(False, description="continpars: replace rejected points "
                                               "by the fit.")
    c_low_reject: float = Field(2.0, ge=0, description="continpars: low rejection, "
                                                       "sigma.")
    c_high_reject: float = Field(2.0, ge=0, description="continpars: high rejection, "
                                                        "sigma.")
    c_niterate: int = Field(10, ge=0, description="continpars: rejection iterations.")
    c_grow: float = Field(1.0, ge=0, description="continpars: rejection growing "
                                                 "radius, pixels.")
    f_type: Literal["ramp", "welch", "hanning", "square"] = Field(
        "ramp", description="filtpars: the filter's window.")
    f_cuton: int = Field(0, description="filtpars: wavenumber where it begins.")
    f_cutoff: int = Field(0, description="filtpars: wavenumber where it ends (ramp: "
                                         "begins to fall).")
    f_fullon: int = Field(0, description="filtpars: ramp at full value.")
    f_fulloff: int = Field(0, description="filtpars: ramp back to zero.")
    keywpars: str = Field("", description="Header keywords other than the defaults: "
                                          "'ut=UTSTART exptime=ITIME vhelio=VH'.")
    observatory: str = Field("kpno", description="Observatory, when the image's OBSERVAT "
                                                 "does not say.")
    interp: Literal["poly5", "poly3", "linear", "nearest", "spline3", "sinc"] = Field(
        "poly5", description="rv.interp: the resampling's interpolant.")
    z_threshold: float = Field(0.2, description="rv: |z| from which the table gives z "
                                                "instead of km/s.")
    tolerance: float = Field(1e-5, description="rv: the fit's convergence tolerance.")
    maxiters: int = Field(100, ge=1, description="rv: most iterations of the fit.")
    dispaxis: int = Field(1, ge=1, le=2, description="rv: dispersion axis of a 2-D "
                                                     "image.")
    nsum: int = Field(1, ge=1, description="rv: lines summed from a 2-D image.")


@register
class Fxcor(Task[FxcorParams]):
    """IRAF's fxcor (noao.rv), in batch: radial velocities by Fourier cross-correlation
    against templates, IRAF's .txt and .log identical to IRAF 2.18's on 40 cases --
    the FFTs, the fits and the f2c arithmetic included. The Lorentzian, with which
    IRAF 2.18's fxcor dies, takes the REAL branch its code keeps. Not ported: the
    interactive mode, the .gki of the plots, the sinc and deblend fits."""

    name = "fxcor"
    package = "rv"
    description = "Radial velocities by Fourier cross-correlation (IRAF's fxcor)."
    Params = FxcorParams

    def plan(self, params: FxcorParams) -> list[Step]:
        p = params
        return [Step("read", f"rebin {p.rebin}, continuum {p.continuum}",
                     why=WHY["fxcor_read"]),
                Step("correlate", f"apodize {p.apodize:g}, filter {p.filter}",
                     why=WHY["fxcor_correlate"]),
                Step("fit", p.function, why=WHY["fxcor_fit"]),
                Step("velocity", p.observatory, why=WHY["fxcor_velocity"]),
                Step("record", p.output or "nothing written", why=WHY["fxcor_record"])]

    def execute(self, params: FxcorParams) -> TaskResult:
        import getpass
        import platform
        import time

        from ..core import fxcor, images
        from ..core.provenance import _version

        p = params
        keywords = _keywords(p.keywpars, FXCOR_KEYWORDS)

        def names(items: list[str]) -> list[str]:
            out = []
            for item in items:
                for word in item.replace(",", " ").split():
                    if word.startswith("@"):
                        out += [str(s) for s in images.expand([word])]
                    else:
                        out.append(word)
            return out

        objects, templates = names(p.objects), names(p.templates)
        settings = fxcor.Settings(
            apertures=p.apertures, continuum=p.continuum, filter=p.filter, rebin=p.rebin,
            pixcorr=p.pixcorr, osample=p.osample, rsample=p.rsample, apodize=p.apodize,
            function=p.function, width=p.width, height=p.height, peak=p.peak,
            minwidth=p.minwidth, maxwidth=p.maxwidth, weights=p.weights,
            background=p.background, window=p.window, wincenter=p.wincenter,
            output=p.output, verbose=p.verbose, imupdate=p.imupdate,
            observatory=p.observatory, c_sample=p.c_sample, c_function=p.c_function,
            naverage=p.c_naverage, order=p.c_order, replace=p.c_replace,
            low_reject=p.c_low_reject, high_reject=p.c_high_reject,
            niterate=p.c_niterate, grow=p.c_grow, f_type=p.f_type, cuton=p.f_cuton,
            cutoff=p.f_cutoff, fullon=p.f_fullon, fulloff=p.f_fulloff,
            keywords=keywords, dispaxis=p.dispaxis, nsum=p.nsum,
            z_threshold=p.z_threshold, tolerance=p.tolerance, maxiters=p.maxiters,
            interp=p.interp)
        user, host = getpass.getuser(), platform.node()
        version = f"harwood {_version()}"
        sysid = f"{version} {user}@{host} {time.strftime('%a %H:%M:%S %d-%b-%Y')}"
        run = fxcor.Fxcor(settings, sysid, version, user, host)
        try:
            run.run(objects, templates)
        except fxcor.FxcorError as error:
            advice.fail(str(error), "check the spectra's names and dispersion, the "
                                    "apertures and the filtpars")
        outputs, stdout = [], []
        if run.txt is not None:
            if run.to_stdout:
                stdout = "".join(run.txt).splitlines()
            else:                       # rv_open creates it before any check
                path = Path(f"{p.output}.txt")
                with path.open("a", encoding="utf-8") as fd:
                    fd.write("".join(run.txt))
                outputs.append(path)
        if run.log is not None:
            path = Path(f"{p.output}.log")
            with path.open("a", encoding="utf-8") as fd:
                fd.write("".join(run.log))
            outputs.append(path)
        outputs += [Path(f) for f in dict.fromkeys(run.updated)]
        warnings = [advice.warn(line.strip(), "check the spectra's headers (DATE-OBS, "
                                              "UT, EXPTIME, RA, DEC, EPOCH, VHELIO), "
                                              "the apertures and the output name")
                    for line in "".join(run.stderr).splitlines() if line.strip()]
        return TaskResult(outputs=outputs, steps=self.plan(params), stdout=stdout,
                          data={"correlations": run.results}, warnings=warnings)
