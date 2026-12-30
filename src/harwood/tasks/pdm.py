"""pdm: the period of a light curve, by phase dispersion minimization."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult


class PdmParams(TaskParams):
    input: list[str] = Field(
        ..., description="Files of the light curve: time, magnitude and, if there is one, "
                         "error; or magnitudes alone. Several are read as one.",
        json_schema_extra={"positional": True})
    minp: float = Field(0.0, ge=0.0, description="Shortest period to search, in the unit of "
                                                 "the times.")
    maxp: float = Field(0.0, ge=0.0, description="Longest period. With both 0, from twice "
                                                 "the least separation of the times to four "
                                                 "times all of them.")
    ntheta: int = Field(200, ge=1, description="Trial periods between them: more "
                                               "for long series and short periods.")
    autoranges: bool = Field(False, description="Cut the times into ranges at the long gaps "
                                                "and fold each one by itself.")
    nsigma: float = Field(3.0, gt=0, description="With --autoranges, a gap is long when "
                                                 "it is this many standard deviations over "
                                                 "the mean.")
    pluspoint: int = Field(50, ge=0, description="Up to this many points are drawn as +, "
                                                 "more as dots.")
    flip: bool = Field(False, description="Magnitudes upside down, the bright ones on top.")
    interactive: bool = Field(False, description="Open the graph and its keys: k for theta, "
                                                 "p for the phase curve at the cursor, f to "
                                                 "fit (IRAF's interactive=yes).")
    cursor: str = Field("", description="The keys from a file instead of the window, as "
                                        "IRAF's graphics cursor file: x y wcs key.")
    batchfile: str = Field("", description="Write the whole report there too, the data and "
                                           "the phase curve with it; added to what the file "
                                           "has.")
    plotfile: str = Field("", description="The graphs in SVG: <plotfile>_data.svg, _theta "
                                          "and _phase.")


@register
class Pdm(Task[PdmParams]):
    """IRAF's pdm: the light curve folded at each trial period, and the one that spreads
    least; its significance, amplitude, epoch and phase curve, in batch or with its keys.
    The numbers are IRAF's on nine light curves and eight sessions of keys."""

    name = "pdm"
    package = "astutil"
    description = "Find the period of a light curve by phase dispersion minimization."
    Params = PdmParams

    def plan(self, params: PdmParams) -> list[Step]:
        limits = f"{params.minp:g} to {params.maxp:g}" if params.minp or params.maxp else \
            "from the times themselves"
        by_hand = bool(params.interactive or params.cursor)
        return [
            Step("read", ", ".join(params.input),
                 why="One number a line is a magnitude, two a time and a magnitude, three "
                     "have an error. A line with fewer than the first is left out and said."),
            Step("search", f"{params.ntheta} periods, {limits}",
                 why="Folded at a wrong period the magnitudes are mixed, and each bin of "
                     "phase spreads as much as all the data: theta is near 1. At the right "
                     "one each bin holds one part of the curve, and theta falls. Twice the "
                     "period, and the aliases of the sampling, fall too."),
            Step("judge", "significance, amplitude, epoch and phase curve",
                 why="The magnitudes are shuffled a hundred times over the same times; the "
                     "significance is the part of them that do worse at that period. 1 is "
                     "'none of a hundred', which is not a proof: the shuffles are made at "
                     "one period and not over all those searched.",
                 skipped=by_hand, reason="with the keys g, a and p"),
        ]

    def execute(self, params: PdmParams) -> TaskResult:
        from ..core import igsfit, images, pdm

        steps = self.plan(params)
        names: list[str] = []
        for item in params.input:
            for piece in images.split_list(item):
                found = [str(s.path) for s in images.expand([piece])]
                if not found or not all(Path(name).is_file() for name in found):
                    advice.fail(f"Cannot open file ({piece})", "check the name of the light "
                                "curve", FileNotFoundError)
                names += found
        try:
            x, y, errors, said = pdm.read(names)
        except OSError as error:
            advice.fail(str(error), "check the light curve's file")
        warnings = [advice.warn(re.sub(r"\s+$", "", text),
                                "the line was left out: give it as many columns as the first, "
                                "or take it away") for text in said]
        if x.size < 2:
            advice.fail(f"{x.size} points were read from {', '.join(names)}",
                        "a line is time and magnitude, separated by blanks")
        steps[0].measured = {"points": x.size, "left out": len(said)}
        if (x[1:] < x[:-1]).any():
            warnings.append(advice.warn(
                "the times are not in order", "sort the file by its first column (sort -n): "
                "the ranges, the gaps and the limits are taken from the order"))
        s = pdm.Session(x, y, errors, ",".join(params.input), params.minp, params.maxp,
                        params.ntheta, params.pluspoint, params.flip)
        try:
            if params.autoranges:
                steps[1].measured["ranges"] = max(1, s.autorange(params.nsigma) + 1)
            if params.cursor or params.interactive:
                return self._by_hand(params, s, igsfit, steps, warnings)
            return self._batch(params, s, pdm, steps, warnings)
        except pdm.PdmError as error:
            advice.fail(str(error), "give --minp and --maxp in the unit of the times, the "
                                    "second the larger, and a file with enough points")

    def _by_hand(self, params, s, igsfit, steps, warnings) -> TaskResult:
        if params.cursor:
            if not Path(params.cursor).is_file():
                advice.fail(f"cursor file '{params.cursor}' does not exist",
                            "write a key a line, as x y wcs key, or use --interactive",
                            FileNotFoundError)
            s.run_commands(igsfit.reads(Path(params.cursor).read_text(encoding="utf-8")))
        else:
            from ..viewer import pdm_panel

            pdm_panel.run(s, title=f"pdm · {s.name}")
        outputs = []
        if params.batchfile:
            outputs.append(self._write(params.batchfile, s.show(True)))
        if params.plotfile:
            outputs += self._plots(params.plotfile, {s.kind: s.frame()})
        return self._result(s, outputs, s.out.replace("\a", "").splitlines(), steps, warnings)

    def _batch(self, params, s, pdm, steps, warnings) -> TaskResult:
        frames = {pdm.DATA: s.frame()}
        if s.pmin < pdm.EPS and s.pmax < pdm.EPS:
            s.default_limits()
        s.all_theta(pdm.PERIOD)
        frames["theta"] = s.frame()
        best = s.minr
        significance = s.significance(best)
        report = pdm.say("significance at this minimum = %g\n", significance)
        s.phase(best)
        frames[pdm.PHASE] = s.frame()
        steps[1].measured.update({"period": f"{best:.6g}",
                                  "theta": f"{float(s.yth.min()):.4g}"})
        steps[2].measured = {"significance": f"{significance:.2f}",
                             "amplitude": f"{s.amplitude:.4g}"}
        outputs = []
        if params.batchfile:
            outputs.append(self._write(params.batchfile, report + s.show(True)))
        if params.plotfile:
            outputs += self._plots(params.plotfile, frames)
        at = int(abs(s.xth - best).argmin())
        if s.ntheta > 3 and at in (0, 1, s.ntheta - 2, s.ntheta - 1):
            warnings.append(advice.warn(
                f"the smallest theta is at the end of the search, {best:.6g}",
                "widen it with --minp and --maxp: the period may be outside"))
        elif s.ntheta > 3:
            # the phase slips by this over all the data, from one trial to the next
            slip = float(s.x[-1] - s.x[0]) * abs(1 / s.xth[at] - 1 / s.xth[at + 1])
            if slip > 0.5 and s.sample == "*":
                warnings.append(advice.warn(
                    f"from one trial period to the next the last points turn {slip:.1f} of a "
                    "cycle, and the best period may fall between two",
                    f"try --ntheta {int(s.ntheta * slip / 0.1) + 1}, or a shorter search"))
        if significance < 0.95:
            warnings.append(advice.warn(
                f"{round(100 * (1 - significance))} of 100 shuffles of the data do as well "
                "at this period", "it may be chance: more data, or another range of periods"))
        return self._result(s, outputs, (report + s.show()).splitlines(), steps, warnings,
                            significance)

    @staticmethod
    def _write(name: str, text: str) -> Path:
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8", newline="\n") as file:
            file.write(text)
        return path

    @staticmethod
    def _plots(base: str, frames: dict) -> list[Path]:
        base = base.removesuffix(".svg")
        out = []
        for kind, frame in frames.items():
            path = Path(f"{base}_{kind}.svg")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(frame.graph().svg(), encoding="utf-8")
            out.append(path)
        return out

    @staticmethod
    def _result(s, outputs, lines, steps, warnings, significance=None) -> TaskResult:
        data = {"points": int(s.x.size), "used": int(s.inuse.sum()), "minp": s.pmin,
                "maxp": s.pmax, "period": s.minr or None,
                "frequency": 1 / s.minr if s.minr else None,
                "amplitude": s.amplitude or None, "epoch": s.epoch or None}
        if significance is not None:
            data["significance"] = significance
        return TaskResult(outputs=outputs, data=data, stdout=lines, steps=steps,
                          warnings=warnings)
