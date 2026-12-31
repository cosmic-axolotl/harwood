"""echelle -- wavelengths for the orders of an echelle: ecidentify and ecreidentify.

An echelle's orders are short and many, and some have hardly a lamp line. They are not
independent, though: order number times wavelength is almost the same function of the pixel
in all of them. So the lines of every order are fitted at once, by a surface in pixel and
order (core/ecidentify.py), and the orders with few lines are held by those with many.

The solution goes to `database/ec<image>`, where ecreidentify and dispcor look for it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult

WHY = {
    "read": "The orders of an extracted echelle spectrum, one aperture each: what apall "
            "makes with its echelle format. A frame not extracted yet has no orders to "
            "tell apart.",
    "catalogue": "The laboratory wavelengths of the lamp, in air. An echelle resolves so "
                 "much that thorium-argon is nearly the only lamp with enough lines, some "
                 "in every order.",
    "mark": "Two lines in each of three orders, one near each end of the range and one in "
            "the middle, are enough to start: j, k and o change order, and m marks. The "
            "surface then says where every line of the list falls in all of them.",
    "fit": "order x wavelength against pixel and order. Which order an aperture is need "
           "not be known: only with the right offset do the products of all the orders "
           "fall on one smooth surface, so it is moved until the residuals are least.",
    "write": "The features and the surface go to database/ec<image>. dispcor finds them "
             "through the REFSPEC1 keyword refspectra writes, or --reference.",
    "reference": "The arc already identified. Its features are where the lines were that "
                 "night, on that exposure.",
    "carry": "The spectrograph flexes and the lamp stays the same: each line is looked for "
             "where it was, plus the shift. The shift is in order x wavelength, so one "
             "number serves every order.",
    "refit": "The surface is fitted again to the lines found, with the order offset kept: "
             "the orders have not changed their numbers overnight.",
}


def _path(name: str) -> str:
    return name if Path(name).exists() or not Path(name + ".fits").exists() \
        else name + ".fits"


def _bare(name) -> str:
    return Path(str(name)).name.removesuffix(".fits")


def _orders(name: str) -> tuple[list, str]:
    """The orders of an extracted spectrum, and its title."""
    import numpy as np
    from astropy.io import fits

    from ..core import dispcor, ecidentify
    from ..core import spectrum as spectra

    path = _path(name)
    if not Path(path).exists():
        advice.fail(f"'{name}' does not exist", "check the name of the extracted arc",
                    FileNotFoundError)
    apertures = spectra.read(path)
    lines = []
    for a in apertures:
        own = a.wavelength if a.wavelength is not None and np.any(a.wavelength) else a.axis
        own = None if own is None else dispcor.SpectrumDispersion(own)
        lines.append(ecidentify.Line(a.number, a.number if a.beam is None else a.beam,
                                     np.asarray(a.flux, dtype=np.float32), own))
    if len({line.data.size for line in lines}) > 1:
        advice.fail(f"the orders of {name} are not all of the same length",
                    "extract them again, without linearizing: an echelle solution is a "
                    "function of the pixel of the detector")
    header = fits.getheader(path)
    return lines, str(header.get("OBJECT", header.get("TITLE", "")))


def _read(name: str, database):
    from ..core import ecidentify

    try:
        return ecidentify.read_record(name, database)
    except FileNotFoundError:
        return None


class EcIdentifyParams(TaskParams):
    images: str = Field(..., description="Extracted echelle arcs, one after another. Commas, "
                                         "globs and @lists expand.")
    coordlist: str = Field(
        "linelists$thar.dat",
        description="Line list of known coordinates. IRAF's linelists$ prefix works "
                    "when IRAF is installed; a path works anywhere.")
    units: str = Field("", description="Coordinate units; left out, the list's.")
    match: float = Field(1.0, gt=0, description="How close a line list entry must be to be "
                                                "matched, in coordinate units.")
    maxfeatures: int = Field(100, ge=1, description="Most features the list or the peaks "
                                                    "may give, over all the orders.")
    zwidth: float = Field(10.0, gt=0, description="Width of the zoomed graph, in "
                                                  "coordinate units.")
    ftype: Literal["emission", "absorption"] = Field("emission", description="Feature type.")
    fwidth: float = Field(4.0, gt=0, description="Feature width in pixels.")
    cradius: float = Field(5.0, ge=0, description="Centring radius in pixels.")
    threshold: float = Field(
        10.0, ge=0, description="Least range of data a feature must span to be centred.")
    minsep: float = Field(2.0, ge=0, description="Least separation between features, px.")
    function: Literal["chebyshev", "legendre"] = Field(
        "chebyshev", description="The surface's function.")
    xorder: int = Field(2, ge=1, description="Its order along the dispersion.")
    yorder: int = Field(2, ge=1, description="Its order across the echelle orders.")
    niterate: int = Field(0, ge=0, description="Rejection iterations.")
    low_reject: float = Field(3.0, ge=0, description="Lower rejection sigma.")
    high_reject: float = Field(3.0, ge=0, description="Upper rejection sigma.")
    autowrite: bool = Field(False, description="Write to the database without asking.")
    gcommands: str = Field("", description="Cursor commands for the keys, 'x y wcs key' "
                                           "per line, up to q for each image, instead of "
                                           "the window.")
    answers: str = Field("", description="With gcommands: the lines the prompts read, in "
                                         "a file: the coordinates m and u ask for.")
    database: Path = Field(Path("."), description="Reduction directory holding database/.")


@register
class EcIdentify(Task[EcIdentifyParams]):
    """IRAF's ecidentify, noao/onedspec/ecidentify: core/ecidentify.py, core/ecsession.py."""

    name = "ecidentify"
    package = "echelle"
    description = "Identify the arc lines of an echelle and fit all its orders together."
    Params = EcIdentifyParams

    def plan(self, params: EcIdentifyParams) -> list[Step]:
        return [Step("read", params.images, why=WHY["read"]),
                Step("catalogue", params.coordlist, why=WHY["catalogue"]),
                Step("mark", "by hand, in the ecidentify panel" if not params.gcommands
                     else f"keys from {params.gcommands}", why=WHY["mark"]),
                Step("fit", f"{params.function}, {params.xorder} in pixel by "
                            f"{params.yorder} in order", why=WHY["fit"]),
                Step("write", "database/ec<image>", why=WHY["write"])]

    def execute(self, params: EcIdentifyParams) -> TaskResult:
        import numpy as np

        from ..core import arc, ecidentify, ecsession, images
        from ..core import identify as idn

        names = [str(spec) for spec in images.expand(params.images)]
        if not names:
            advice.fail(f"'{params.images}' matches nothing.", "check the path",
                        FileNotFoundError)
        linelist = idn.read_linelist(arc.resolve_linelist(params.coordlist)) \
            if params.coordlist.strip() else None
        ec = ecidentify.Echelle(
            [], ecidentify.OrderFit(params.function, params.xorder, params.yorder,
                                    params.niterate, params.low_reject, params.high_reject),
            linelist, params.maxfeatures, params.minsep, params.match, params.ftype,
            params.fwidth, params.cradius, params.threshold,
            params.units or (linelist.units if linelist is not None else ""))
        cursor = replies = None
        if params.gcommands:
            if not Path(params.gcommands).exists():
                advice.fail(f"graphics cursor file '{params.gcommands}' does not exist",
                            "write 'x y 1 key' lines, q ending them", FileNotFoundError)
            cursor = iter(Path(params.gcommands).read_text(encoding="utf-8").splitlines())
            replies = iter(Path(params.answers).read_text(encoding="utf-8").splitlines()
                           if params.answers else [])

        written: list[Path] = []

        def write(record, name, database):
            record.image = _bare(name)
            path = ecidentify.write_record(record, database)
            if path not in written:
                written.append(path)

        session = None
        stdout = stderr = ""
        database = str(params.database)
        queue = list(names)
        while queue:
            image = queue.pop(0)
            lines, title = _orders(image)
            ec.set_lines(lines)
            session = ecsession.EcSession(
                ec, _bare(image), title, params.coordlist if session is None
                else session.coordlist, database, params.zwidth if session is None
                else session.zwidth, params.autowrite, _read, write,
                None if session is None else session.gt,
                "none" if session is None else session.labels,
                None if session is None else session.axes)
            if cursor is not None:
                session.run_commands(cursor, replies)
            else:
                from ..viewer.identify_panel import run as run_identify

                run_identify(session, title=f"ecidentify · {image}")
            stdout, stderr = stdout + session.stdout, stderr + session.stderr
            database = session.database
            if session.write:
                write(session.record(), image, database)
            if session.newimage:            # :image, before the others of the list
                queue.insert(0, session.newimage)

        steps = self.plan(params)
        used = [f for f in ec.features if f.user is not None and f.used]
        rms = ec.rms()
        warnings = []
        steps[0].measured = {"images": len(names), "orders": len(ec.lines),
                             "pixels": ec.npts}
        steps[2].measured = {"features": f"{len(used)} used of {len(ec.features)}",
                             "in orders": len({f.ap for f in used})}
        data = {"features": len(ec.features), "used": len(used), "stdout": stdout,
                "stderr": stderr}
        if ec.fitted:
            step = float(np.median([abs(line.fitdata[-1] - line.fitdata[0])
                                    / (line.data.size - 1) for line in ec.lines]))
            orders = [line.order for line in ec.lines]
            steps[3].measured = {
                "surface": f"{ec.ecf.function}, {ec.ecf.xorder} by {ec.ecf.yorder}",
                "orders": f"{min(orders)} to {max(orders)}",
                "rms": f"{rms:.4f} ({rms / step:.3f} px)" if rms is not None else "-"}
            data.update({"rms": rms, "orders": (min(orders), max(orders)),
                         "offset": ec.ecf.offset, "slope": ec.ecf.slope})
            if rms is not None and rms / step > 0.3:
                warnings.append(advice.warn(
                    f"the solution scatters by {rms / step:.2f} px, looser than an arc line "
                    "centre is measured. Something is matched to the wrong list entry, or "
                    "the orders have the wrong numbers.",
                    "mark two lines in each of three orders far apart, fit with :xorder 2 "
                    "and :yorder 2, and raise them only after l has found the rest"))
            rival = ec.rival()
            if rival is not None and rival[1] < 1.1 * rival[2] and rival[3] != ec.ecf.offset:
                other, value, here, simple = rival
                warnings.append(advice.warn(
                    f"the lines do not settle the numbers of the orders: with the offset "
                    f"{ec.ecf.offset} the surface leaves {here:.4f}, and with {other} "
                    f"{value:.4f}. The wavelengths are good either way where there are "
                    "lines, and may not be where there are none.",
                    f"with :xorder 3 and :yorder 3 the best offset is {simple}; if the "
                    "instrument's manual agrees, type it with o in the fit, after the last f"))
            if len(used) <= ec.ecf.xorder * ec.ecf.yorder:
                warnings.append(advice.warn(
                    f"{len(used)} lines for the {ec.ecf.xorder * ec.ecf.yorder} coefficients "
                    "of the surface: it passes through them all, and its rms says nothing.",
                    "mark lines in more orders, or lower --xorder and --yorder"))
        if not written:
            warnings.append(advice.warn(
                "nothing was written to the database.",
                "answer yes at the end to keep the features, or give --autowrite"))
        return TaskResult(outputs=written, steps=steps, warnings=warnings, data=data,
                          history=[f"ecidentify: {len(used)} features"
                                   + (f", rms {rms:.4f}" if rms is not None else "")])


class EcReidentifyParams(TaskParams):
    images: str = Field(..., description="Extracted echelle arcs to reidentify. Commas, "
                                         "globs and @lists expand.")
    reference: str = Field(..., description="The arc ecidentify solved.")
    shift: str = Field("0", description="Shift from the reference to these, in order x "
                                        "wavelength; INDEF finds it from the peaks.")
    cradius: float = Field(5.0, ge=0, description="Centring radius in pixels.")
    threshold: float = Field(
        10.0, ge=0, description="Least range of data a feature must span to be centred.")
    refit: bool = Field(True, description="Fit the surface again; off, only shift it.")
    logfiles: str = Field("logfile", description="Files the log is appended to "
                                                 "(comma separated; empty for none).")
    database: Path = Field(Path("."), description="Reduction directory holding database/.")


@register
class EcReidentify(Task[EcReidentifyParams]):
    """IRAF's ecreidentify, noao/onedspec/ecidentify/t_ecreid.x."""

    name = "ecreidentify"
    package = "echelle"
    description = "Carry an echelle arc's solution to other arcs."
    Params = EcReidentifyParams

    def plan(self, params: EcReidentifyParams) -> list[Step]:
        return [Step("reference", params.reference, why=WHY["reference"]),
                Step("carry", f"to {params.images}, shift {params.shift}", why=WHY["carry"]),
                Step("refit", "the surface again" if params.refit else "a shift only",
                     why=WHY["refit"]),
                Step("write", "database/ec<image>", why=WHY["write"])]

    def execute(self, params: EcReidentifyParams) -> TaskResult:
        from ..core import ecidentify, images
        from ..core.iraffmt import INDEF, ctod
        from ..core.iraffmt import printf as fmt

        value = ctod(params.shift)
        shift = None if value is None or abs(value) >= INDEF else float(value)
        names = [str(spec) for spec in images.expand(params.images)]
        if not names:
            advice.fail(f"'{params.images}' matches nothing.", "check the path",
                        FileNotFoundError)

        def g(number, digits, width):
            text = "INDEF" if number is None else fmt(float(number), "g", digits,
                                                      width=width, double=True)
            return text.rjust(width)

        log = [f"  Reference image = {params.reference}, "
               f"Refit = {'yes' if params.refit else 'no'}",
               f"{'Image':>20}  {'Found':>7} {'Fit':>7} {'Pix Shift':>9}  "
               f"{'User Shift':>10}  {'Z Shift':>7}  {'RMS':>7}"]
        steps = self.plan(params)
        warnings, written, rows = [], [], []
        for name in names:
            lines, _ = _orders(name)
            record = ecidentify.read_record(params.reference, params.database)
            # t_ecreidentify sets these before the record's are read over them
            ec = ecidentify.Echelle(lines, record.ecf, cradius=params.cradius,
                                    threshold=params.threshold, units=record.units)
            ec.features = record.features
            ec.limit()
            if not ec.features:
                advice.fail(f"{params.reference} has no features in the orders of {name}",
                            "the apertures of both must have the same numbers",
                            RuntimeError)
            ec.update()
            ec.fit_features()
            here = shift
            if here is None:
                ec.fwidth, ec.ftype = ec.features[0].fwidth, ec.features[0].ftype
                ec.minsep, ec.maxfeatures = 1.0, 20
                here = ec.correlate()
            before, total = len(ec.features), 0.0
            old = [(f, f.fit) for f in ec.features]
            kept, pix_shift, z_shift = ecidentify.recentred(ec, here)[:3]
            wanted = {id(f) for f in kept}
            for feature, fit in old:
                if id(feature) in wanted:
                    total += (ec.fitpt(feature.ap, feature.pix) - fit) * (feature.order or 0)
                    # those the reference rejected are fitted again, or stay out of a shift
                    feature.used = params.refit or ecidentify._trusted(feature)
            ec.features = kept
            if params.refit and len(kept) > 1 and ec.fitted:
                try:
                    ec.dofit(fixed=True)
                except (ecidentify.EcfitError, ecidentify.gsurfit.GsurfitError) as error:
                    warnings.append(advice.problem(
                        f"{name}: {error}; it has no solution.",
                        "too few lines were found: check the shift, or give INDEF"))
                    continue
            else:
                ec.doshift()
            if ec.newecf:
                ec.update()
                ec.fit_features()
            found = len(ec.features)
            fitted = sum(f.used for f in ec.features)
            if found:
                written.append(ecidentify.write_record(ecidentify.EchelleRecord(
                    _bare(name), ec.features, ec.ecf, record.units, record.coordlist),
                    params.database))
            many = max(1, found)
            rms = ec.rms()
            rows.append((found, before, rms))
            log.append(f"{_bare(name):>20}  {found:3d}/{before:<3d} {fitted:3d}/{found:<3d} "
                       f"{g(pix_shift / many, 3, 9)}  {g(total / many, 3, 10)}  "
                       f"{g(z_shift / many, 3, 7)}  {g(rms, 3, 7)}")
            if found < 0.8 * before:
                warnings.append(advice.warn(
                    f"{name}: {found} of the reference's {before} lines were found. Those may "
                    "be other lines, near where the right ones should have been.",
                    "give --shift INDEF, which finds the shift from the peaks, or identify "
                    "this arc by hand with ecidentify"))
        for target in [t.strip() for t in params.logfiles.split(",") if t.strip()]:
            if target.upper() == "STDOUT":
                continue
            with open(Path(params.database) / target, "a", encoding="utf-8") as handle:
                handle.write("\n".join(["", "ECREIDENTIFY: harwood", *log]) + "\n")
        steps[1].measured = {"arcs": len(rows),
                             "lines found": ", ".join(f"{a} of {b}" for a, b, _ in rows)}
        steps[2].measured = {"rms": ", ".join("-" if r is None else f"{r:.4f}"
                                              for _, _, r in rows)}
        return TaskResult(outputs=written, steps=steps, warnings=warnings,
                          data={"text": log, "spectra": len(rows)},
                          history=[f"ecreidentify: {len(rows)} arcs from "
                                   f"{params.reference}"])
