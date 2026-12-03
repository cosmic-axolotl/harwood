"""rv -- IRAF's radial velocity package (noao.rv).

harwood carries its rvidlines: velocities from lines marked by hand in a spectrum,
an older fork of identify that fits a redshift instead of a dispersion, matches a
line list at that redshift, and logs each line's velocity with the heliocentric
correction of the header. The computation is core/rvidlines.py, held to IRAF 2.18's
character for character. fxcor and rvreidlines are not ported yet.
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


def _keywords(text: str) -> dict[str, str]:
    out = {}
    for word in text.split():
        if "=" not in word:
            advice.fail(f"keywpars entry '{word}' is not name=KEYWORD",
                        "write them as 'date_obs=DATE ut=UTSTART'")
        name, value = word.split("=", 1)
        if name not in ("date_obs", "ut", "ra", "dec", "epoch"):
            advice.fail(f"keywpars has no '{name}'", "the names are date_obs, ut, ra, "
                        "dec and epoch")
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
