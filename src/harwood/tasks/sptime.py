"""IRAF's obsutil package: sptime, how long to expose a spectrograph, and cgiparse.

From iraf-community 2.18, noao/obsutil/src/sptime (core/sptime.py, core/sptext.py,
core/spgrating.py and core/sptables.py). See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult

WHY = {
    "tables": "A spectrograph is described once, in a file, and a run only says what changes. "
              "What is given here comes before what a table says.",
    "disperser": "The lines per mm, the blaze and the angle of the instrument say where each "
                 "wavelength falls and how much of its light goes there, when nobody has "
                 "measured it.",
    "sizes": "The slit in pixels decides how many of them the star's light is spread over, "
             "and each one brings its own readout noise.",
    "snr": "The photons that arrive, over the root of all that were counted: the star's, the "
           "sky's, the dark current's, and the noise of each readout squared.",
    "time": "The S/N does not grow in step with the time when the readout weighs, so the time "
            "is tried and corrected until the S/N asked for comes out.",
    "expose": "The time is divided so that no exposure is longer than --maxexp.",
    "output": "The centre is one wavelength; the blaze, the detector and the sky change along "
              "the spectrum.",
}


class SptimeParams(TaskParams):
    time: float | None = Field(
        None, description="Total exposure time, in seconds; empty is what --sn takes.")
    sn: float = Field(
        25.0, description="The S/N per pixel to reach at the central wavelength, without "
                          "--time.")
    # ---- source and background
    spectrum: str = Field(
        "blackbody", description="The source: blackbody, flambda_power, fnu_power, or a table"
                                 " of Angstroms and ergs/s/cm^2/A.")
    spectitle: str = Field("", description="The source's title.")
    E: float = Field(
        0.0, description="E(B-V) to redden the source by, leaving it as it is at --refwave.")
    R: float = Field(3.1, gt=0, description="A(V)/E(B-V).")
    sky: str = Field(
        "", description="Sky: a table of Angstroms, the moon's phase if it has it, and "
                        "ergs/s/cm^2/A/arcsec^2.")
    skytitle: str = Field("", description="The sky's title.")
    extinction: str = Field(
        "", description="Extinction: a table of Angstroms and magnitudes per airmass, or a "
                        "number.")
    exttitle: str = Field("", description="The extinction's title.")
    # ---- models of the source
    refwave: float | None = Field(
        None, description="Where the source has --refflux, in --units; empty is the central "
                          "wavelength.")
    refflux: float = Field(10.0, description="The source's flux or magnitude there.")
    funits: str = Field(
        "AB", description="Units of --refflux: AB, F_lambda, F_nu, or the band of a "
                          "magnitude: U B V R I J H Ks K L L' M.")
    temperature: float = Field(6000.0, gt=0, description="The blackbody's temperature, in K.")
    index: float = Field(0.0, description="The power law's index.")
    # ---- observation
    seeing: float = Field(1.0, gt=0, description="FWHM of a star, in arcseconds.")
    airmass: float = Field(1.0, ge=0, description="Airmass; it counts with an --extinction.")
    phase: float = Field(
        0.0, ge=0, le=14, description="The moon: 0 is new, 14 full. It counts when the sky's "
                                      "table has it.")
    thermal: float = Field(
        0.0, description="Temperature of the telescope and the instrument, in K, for an "
                         "--emissivity to shine at.")
    wave: float | None = Field(
        None, description="Central wavelength, in --units; empty is where the disperser works"
                          " best.")
    order: int | None = Field(
        None, description="The disperser's order; empty is the nearest to --wave, or 1.")
    xorder: int | None = Field(None, description="The cross disperser's order.")
    width: float | None = Field(
        None, description="The slit's width: arcseconds, or pixels of the detector if "
                          "negative.")
    length: float | None = Field(None, description="The slit's length, the same way.")
    diameter: float | None = Field(
        None, description="A round aperture's or a fibre's diameter, the same way; "
                          "millimetres when it is a fibre table that has it.")
    xbin: int = Field(1, ge=1, description="Detector binning along the dispersion.")
    ybin: int = Field(1, ge=1, description="Detector binning across it.")
    # ---- calculation
    search: str = Field(
        "", description="Directories to look for the tables in, separated by commas; the "
                        "current one comes first.")
    minexp: float = Field(0.01, description="Shortest exposure, in seconds.")
    maxexp: float = Field(
        3600.0, description="Longest exposure, in seconds: a longer time is divided.")
    units: str = Field(
        "Angstroms", description="Units of the wavelengths asked for and shown: Angstroms, "
                                 "nm, microns, wn, ev... The tables' are always Angstroms.")
    skysub: str = Field(
        "", description="How the sky is taken out: none, longslit, multiap (other fibres) or "
                        "shuffle. Empty goes by the aperture.")
    nskyaps: int = Field(10, ge=0, description="How many apertures of sky, with multiap.")
    subpixels: int | None = Field(
        None, ge=1, description="Parts to divide each pixel in, for tables with finer detail "
                                "than it.")
    sensfunc: str = Field(
        "", description="A measured sensitivity function, for the output correction: "
                        "Angstroms and 2.5 (log counts/s/A - log flux).")
    # ---- output
    output: str = Field(
        "", description="What to give across the detector, separated by commas, or ALL: "
                        "counts, snr, object, rate, atmosphere, telescope, adc, aperture, "
                        "fiber, filter, filter2, collimator, disperser, xdisperser, "
                        "corrector, camera, detector, spectrograph, emissivity, thruput, "
                        "sensfunc, correction.")
    nw: int = Field(101, ge=1, description="At how many wavelengths.")
    list: str = Field("", description="File the quantities are added to, as columns.")
    graphics: str = Field(
        "stdgraph", description="stdgraph: the window when there is a screen, else SVG files "
                                "in this run's directory; a name ending in .svg writes them "
                                "by it; empty is no graphs.")
    interactive: bool = Field(
        True, description="Show the graphs in the window, one at each key.")
    # ---- spectrograph
    specpars: str = Field(
        "", description="The spectrograph's parameters from a file IRAF's eparam saved (:e "
                        "name.par); those given here come first.")
    spectrograph: str = Field(
        "", description="Table of the spectrograph: transmission of what no other table has, "
                        "and any of these parameters, as '# colfl = 0.8'.")
    title: str = Field("", description="The spectrograph's title.")
    apmagdisp: float | None = Field(
        None, description="Magnification of the aperture along the dispersion, besides the "
                          "cameras' and the grating's.")
    apmagxdisp: float | None = Field(None, description="The same, across it.")
    inoutangle: float | None = Field(
        None, description="Angle between the light that reaches the grating and the one that "
                          "leaves it, in degrees.")
    xinoutangle: float | None = Field(None, description="The same, of the cross disperser.")
    # ---- telescope
    telescope: str = Field("", description="Telescope transmission: a table, or a number.")
    teltitle: str = Field("", description="The telescope's title.")
    area: float | None = Field(None, description="Collecting area, in m^2; 1 without one.")
    scale: float | None = Field(
        None, description="Scale at the aperture, in arcsec/mm; 10 without one.")
    emissivity: str = Field(
        "", description="Emissivity of the telescope and the instrument: a table, or a "
                        "number.")
    emistitle: str = Field("", description="The emissivity's title.")
    corrector: str = Field("", description="Corrector transmission: a table, or a number.")
    cortitle: str = Field("", description="The corrector's title.")
    adc: str = Field(
        "", description="Atmospheric dispersion compensator transmission: a table, or a "
                        "number.")
    adctitle: str = Field("", description="The compensator's title.")
    # ---- disperser
    disperser: str = Field(
        "", description="Efficiency of the disperser's first order: a table, or a number; "
                        "other orders by its parameters eff2, eff3...")
    disptitle: str = Field("", description="The disperser's title.")
    disptype: str = Field(
        "", description="grating, grism or generic, with the same dispersion everywhere. "
                        "Empty is generic.")
    gmm: float | None = Field(None, description="The disperser's lines per mm.")
    blaze: float | None = Field(
        None, description="Blaze angle of the disperser, or a grism's prism angle, in "
                          "degrees.")
    oref: int | None = Field(
        None, description="Order the disperser's --wavelength and --dispersion are of; 1 "
                          "without one.")
    wavelength: float | None = Field(
        None, description="The disperser's blaze wavelength, in Angstroms.")
    dispersion: float | None = Field(
        None, description="The disperser's dispersion there, in A/mm.")
    indexref: float | None = Field(
        None, description="Index of refraction of the disperser, a grism.")
    eff: float | None = Field(
        None, description="The disperser's peak efficiency, when no table has it.")
    # ---- crossdisperser
    xdisperser: str = Field(
        "", description="Efficiency of the cross disperser's first order: a table, or a "
                        "number; other orders by its parameters eff2, eff3...")
    xdisptitle: str = Field("", description="The cross disperser's title.")
    xdisptype: str = Field(
        "", description="grating, grism or generic, with the same dispersion everywhere. "
                        "Empty is no cross disperser.")
    xgmm: float | None = Field(None, description="The cross disperser's lines per mm.")
    xblaze: float | None = Field(
        None, description="Blaze angle of the cross disperser, or a grism's prism angle, in "
                          "degrees.")
    xoref: int | None = Field(
        None, description="Order the cross disperser's --xwavelength and --xdispersion are "
                          "of; 1 without one.")
    xwavelength: float | None = Field(
        None, description="The cross disperser's blaze wavelength, in Angstroms.")
    xdispersion: float | None = Field(
        None, description="The cross disperser's dispersion there, in A/mm.")
    xindexref: float | None = Field(
        None, description="Index of refraction of the cross disperser, a grism.")
    xeff: float | None = Field(
        None, description="The cross disperser's peak efficiency, when no table has it.")
    # ---- aperture and filters
    aperture: str = Field(
        "", description="Light that passes the aperture, by its size over the seeing: a "
                        "table, or a number. Empty is a gaussian star's.")
    aptitle: str = Field("", description="The aperture's title.")
    aptype: str = Field("", description="rectangular or circular; empty goes by the table.")
    fiber: str = Field("", description="Fibre transmission: a table, or a number.")
    fibtitle: str = Field("", description="The fibre's title.")
    filter: str = Field("", description="Filter transmission: a table, or a number.")
    ftitle: str = Field("", description="The filter's title.")
    filter2: str = Field("", description="A second filter's transmission.")
    f2title: str = Field("", description="The second filter's title.")
    block: str = Field("", description="yes: other orders are blocked, and are not added.")
    # ---- collimator and camera
    collimator: str = Field("", description="Collimator transmission: a table, or a number.")
    coltitle: str = Field("", description="The collimator's title.")
    colfl: float | None = Field(
        None, description="Collimator focal length, in metres; 1 without one.")
    camera: str = Field("", description="Camera transmission: a table, or a number.")
    camtitle: str = Field("", description="The camera's title.")
    camfl: float | None = Field(
        None, description="Camera focal length, in metres; 1 without one.")
    resolution: float | None = Field(
        None, description="Camera resolution at the detector, in mm; 2 pixels without one.")
    vignetting: str = Field(
        "", description="Vignetting: a table of mm from the detector's centre and "
                        "transmission.")
    # ---- detector
    detector: str = Field("", description="Detector quantum efficiency: a table, or a number.")
    dettitle: str = Field("", description="The detector's title.")
    ndisp: int | None = Field(
        None, description="Pixels along the dispersion; 2048 without them.")
    pixsize: float | None = Field(None, description="Pixel size, in mm; 0.02 without one.")
    gain: float | None = Field(None, description="Photons per ADU; 1 without one.")
    rdnoise: float | None = Field(None, description="Readout noise, in photons.")
    dark: float | None = Field(None, description="Dark counts, in photons per second.")
    saturation: float | None = Field(
        None, description="Photons that saturate a pixel; the exposures are kept below it.")
    dnmax: float | None = Field(
        None, description="Highest ADU; the exposures are kept below it.")


@register
class Sptime(Task[SptimeParams]):
    """IRAF's sptime, from noao/obsutil/src/sptime."""

    name = "sptime"
    package = "obsutil"
    description = "The S/N of a spectrum before taking it, or the time it takes to get one."
    Params = SptimeParams

    def plan(self, params: SptimeParams) -> list[Step]:
        steps = [Step("tables", params.spectrograph or "the parameters given, no spectrograph "
                      "table", why=WHY["tables"]),
                 Step("disperser", f"{params.disptype or 'the type its table says'}, at "
                      + (f"{params.wave:g} {params.units}" if params.wave
                         else "its best wavelength"), why=WHY["disperser"]),
                 Step("sizes", f"with a seeing of {params.seeing:g} arcsec", why=WHY["sizes"])]
        if params.time is None:
            steps.append(Step("time", f"until the S/N is {params.sn:g} per pixel",
                              why=WHY["time"]))
        else:
            steps.append(Step("expose", f"{params.time:g} seconds", why=WHY["expose"]))
        steps.append(Step("snr", "at the central wavelength", why=WHY["snr"]))
        if params.output.strip():
            steps.append(Step("output", f"{params.output.strip()}, at {params.nw} wavelengths",
                              why=WHY["output"]))
        return steps

    def execute(self, params: SptimeParams) -> TaskResult:
        from ..core import iraffmt, sptext, sptime
        from ..core.provenance import _version
        from ..core.sptables import TableError

        wanted = _outputs(params.output)
        given = params.model_dump()
        if params.specpars.strip():
            given.update({k: v for k, v in _saved(params.specpars.strip()).items()
                          if k not in params.model_fields_set})
        search = [s.strip() for s in params.search.split(",") if s.strip()]
        for folder in search:
            if not Path(folder).is_dir():
                advice.fail(f"--search: no directory '{folder}'", "give those with the tables",
                            FileNotFoundError)
        try:
            st = sptime.Setup(given, search)
            st.expose()
            waves = st.waves()
            result = st.snr(st.wave, st.time)[0]
            doubts = sptext.check(st, waves)
            graphs = [g for g in (sptext.graph(st, n, waves) for n in wanted) if g]
        except TableError as error:
            advice.fail(str(error), "a table is a text file with its columns in increasing "
                        "order, looked for here, in --search, and among harwood's own")
        lines = [*sptext.results(st), *(f"WARNING: {d.message}" for d in doubts), "",
                 *sptext.signal(st, result)]
        warnings = [*st.notes, *doubts, *self._more(st, result, params, wanted, graphs)]
        outputs = []
        if graphs and params.list.strip():
            with open(params.list.strip(), "a", encoding="utf-8") as handle:
                for g in graphs:
                    handle.write("\n".join(sptext.listing(g)) + "\n")
            outputs.append(Path(params.list.strip()))
        if graphs:
            heading = f"harwood {_version()} {iraffmt.cnvtime()}"
            outputs += self._graphs(params, sptext.Session(graphs, heading))
        data = {"wavelength": float(st.wave), "nexp": st.nexp, "time": float(st.time),
                "snr": float(result.snr), "snr_total": float(result.snr) * st.nexp ** 0.5,
                "source": float(result.nobj), "background": float(result.nbkg),
                "dark": float(result.ndark), "noise": float(result.noise),
                "thruput": float(result.thruput), "source_pixels": st.nobjpix,
                "dispersion": float(st.disp[0]), "resolution": float(st.disp[1])}
        return TaskResult(data=data, outputs=outputs, stdout=lines, steps=self.plan(params),
                          warnings=warnings)

    @staticmethod
    def _more(st, result, params, wanted, graphs) -> list:
        out = []
        if result.nobj <= 0:
            out.append(advice.warn(
                "no light of the source arrives at the central wavelength",
                "see that the tables and the disperser reach it: --wave, --order"))
        if result.snr > 0 and result.full_noise > 1.02 * result.noise:
            snr = float(result.nobj) / result.full_noise
            out.append(advice.warn(
                f"with all the noise of taking the sky out the S/N is {snr:.1f}, not "
                f"{float(result.snr):.1f}",
                f"IRAF counts the sky's error in one pixel, and it is taken out of "
                f"{st.nobjpix}: more sky pixels, with --length or --nskyaps, make it matter "
                "less"))
        if st.disptype[0] == "generic" and abs(st.wave - st.gr[0].w) > 0.001 * st.gr[0].w:
            out.append(advice.warn(
                f"a generic disperser is centred on its own {float(st.gr[0].w):g} Angstroms, "
                f"not on the {float(st.wave):g} asked for",
                "give the same --wavelength, or a grating's --gmm and --blaze"))
        missing = [n for n in wanted if n not in {g.name for g in graphs}]
        if missing and params.output.strip() != "ALL":
            out.append(advice.warn(f"there is no {', '.join(missing)} to show",
                                   "give its table, or leave it out of --output"))
        return out

    @staticmethod
    def _graphs(params, session) -> list[Path]:
        from ..core import display, output

        device = params.graphics.strip()
        if not device:
            return []
        if device != "stdgraph" and not device.endswith(".svg"):
            advice.fail(f"no graphics device '{device}'",
                        "use stdgraph (the window, or files without a screen), a name ending "
                        "in .svg, or nothing")
        if device == "stdgraph" and not params.interactive and not params.list.strip():
            device = str(output.directory("sptime") / "sptime.svg")
        elif device == "stdgraph" and not params.interactive:
            return []
        elif device == "stdgraph" and display._autodetect() == "native":
            from ..viewer import page_panel

            page_panel.run(session, KEYS, "sptime")
            return []
        elif device == "stdgraph":
            device = str(output.directory("sptime") / "sptime.svg")
        path = Path(device)
        many = len(session.graphs) > 1
        return [session.draw(g).write(path.with_name(f"{path.stem}_{g.name}.svg") if many
                                      else path) for g in session.graphs]


KEYS = [("space", "the next graph"), ("b", "the one before"), ("q", "quit")]


def _outputs(text: str) -> list[str]:
    from ..core.sptime import OUTPUTS, match

    out = []
    for word in text.replace(",", " ").split():
        if word == "ALL":
            return list(OUTPUTS)
        k = match(word, OUTPUTS)
        if k is None:
            advice.fail(f"unknown output '{word}'", "use ALL, or " + ", ".join(OUTPUTS))
        out.append(OUTPUTS[k])
    return out


def _saved(name: str) -> dict:
    """A parameter file IRAF wrote: name,type,mode,value,min,max,prompt."""
    import csv

    from ..core.sptables import number

    path = Path(name)
    if not path.is_file():
        advice.fail(f"no parameter file '{name}'", "save IRAF's with :e name.par in eparam, "
                    "or put the parameters in a --spectrograph table", FileNotFoundError)
    out = {}
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for row in csv.reader(line for line in lines if not line.startswith("#")):
        if len(row) < 4 or row[0] not in SptimeParams.model_fields:
            continue
        value = row[3].strip()
        if row[1].strip().startswith(("r", "i")):
            value = number(value)
            if value is not None and row[1].strip().startswith("i"):
                value = int(value)
        out[row[0]] = value
    return out


class CgiparseParams(TaskParams):
    query: str = Field("", description="The query, 'task.param=value&task.param=value'; empty "
                                       "is the QUERY_STRING a web server leaves in the "
                                       "environment.",
                       json_schema_extra={"positional": True})


@register
class Cgiparse(Task[CgiparseParams]):
    """IRAF's cgiparse, from noao/obsutil/src/sptime."""

    name = "cgiparse"
    package = "obsutil"
    description = "Set tasks' parameters from a web form's query."
    Params = CgiparseParams

    def plan(self, params: CgiparseParams) -> list[Step]:
        return [Step("parse", params.query or "the QUERY_STRING of the environment",
                     why="A form sends its fields in one line, with & between them, + for a "
                         "blank and %XX for the characters that would be taken for these."),
                Step("set", "in this directory's harwood.yaml",
                     why="It is where a directory keeps its parameters: the next run of each "
                         "task here takes them, and --editpar shows them.")]

    def execute(self, params: CgiparseParams) -> TaskResult:
        from ..core import parfile
        from ..core.params import PROJECT_FILE
        from ..core.registry import list_tasks

        query = params.query or os.environ.get("QUERY_STRING", "")
        steps, warnings, rows, values = self.plan(params), [], [], {}
        tasks = list_tasks()
        for name, text in _pairs(query):
            task, _, param = name.rpartition(".")
            model = tasks[task].Params if task in tasks else None
            param = param.replace("-", "_")
            if model is None or param not in model.model_fields:
                warnings.append(advice.warn(
                    f"'{name}' is no parameter of a task" if task else
                    f"'{name}' does not say whose it is",
                    "write task.param=value; 'harwood help task' lists them"))
                continue
            try:
                value = parfile._coerce(text, model.model_fields[param].annotation, param, 1)
                model.__pydantic_validator__.validate_assignment(model.model_construct(),
                                                                 param, value)
            except ValueError as error:
                why = str(error).splitlines()[-1].split("[type=")[0].strip()
                warnings.append(advice.warn(f"{name}={text} is not taken: "
                                            + why.removeprefix("line 1: "),
                                            "it stays as it was"))
                continue
            values.setdefault(task, {})[param] = value
            rows.append({"task": task, "param": param, "value": value})
        project = Path(PROJECT_FILE)
        for task, those in values.items():
            parfile.apply(task, {"values": those, "cleared": []}, tasks[task].Params, project)
        return TaskResult(data={"rows": rows}, steps=steps, warnings=warnings, stdout=[],
                          outputs=[project] if values else [])


def _pairs(query: str) -> list[tuple[str, str]]:
    from urllib.parse import unquote_plus

    out = []
    for part in query.split("&"):
        name, sign, value = part.partition("=")
        if name and sign:
            out.append((unquote_plus(name), unquote_plus(value)))
    return out
