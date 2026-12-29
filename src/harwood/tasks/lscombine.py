"""lscombine: long-slit frames matched in slit position and wavelength, and combined."""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, TaskResult
from .imcombine import ImCombine, StackParams

WHY = {
    "grid": "The frames' own world systems, from transform, say where each pixel falls on the "
            "slit and in wavelength. The output runs from the smallest to the largest of them "
            "all, in the finest step, unless you give it.",
    "resample": "Each frame interpolated onto that grid, its counts kept. When all of them "
                "are on it already, none is touched: interpolating smooths the noise and "
                "spreads a cosmic ray, so it is not done for nothing.",
}


class LsCombineParams(StackParams):
    combine: Literal["average", "median", "sum"] = Field(  # type: ignore[assignment]
        "average", description="How surviving pixels are combined once rejection is done.")
    interptype: Literal["nearest", "linear", "poly3", "poly5", "spline3"] = Field(
        "spline3", description="How the frames are interpolated.")
    x1: float | None = Field(None, description="The output's first x coordinate, in the "
                                               "units of the world system. Left out, the "
                                               "smallest of all the frames.")
    x2: float | None = Field(None, description="Its last. Left out, the largest.")
    dx: float | None = Field(None, description="Its step. Left out, the finest.")
    nx: int | None = Field(None, ge=2, description="Its columns. Left out, what the others "
                                                   "make them.")
    y1: float | None = Field(None, description="The output's first y coordinate.")
    y2: float | None = Field(None, description="Its last.")
    dy: float | None = Field(None, description="Its step.")
    ny: int | None = Field(None, ge=2, description="Its lines.")
    masktype: Literal["dq", "none", "goodvalue"] = Field(
        "dq", description="dq leaves out the pixels each frame's DQ flags; a frame without a "
                          "DQ flags nothing. goodvalue leaves out those above 0 in the mask "
                          "the frame's BPM names. none uses every pixel, IRAF's default.")
    logfile: str = Field("STDOUT", description="Where the log goes: STDOUT is shown, a file "
                                               "is appended to, empty keeps none.")

    # What the engine asks of imcombine and has one answer here.
    project: ClassVar[bool] = False
    offsets: ClassVar[str] = "none"
    ccdtype: ClassVar[str] = ""
    subsets: ClassVar[bool] = False
    maskvalue: ClassVar[str] = "0"


def _order(n: int) -> list[int]:
    """The frames in the order given. IRAF reads its temporary images back by name, so that
    of a dozen the eleventh comes third, and takes the third's scale from a file."""
    return list(range(n))


def _kept(data, pixtype: str):
    """The resampled frame, in real. IRAF writes it back in the input's pixel type: whole
    counts, and zeros where it does not reach, for a 16-bit frame."""
    return data


@register
class LsCombine(ImCombine):
    """IRAF's lscombine, from noao/twodspec/longslit/lscombine. Checked pixel for pixel
    against IRAF 2.18."""

    name = "lscombine"
    package = "longslit"
    description = "Combine long-slit frames matched in slit position and wavelength."
    Params = LsCombineParams  # type: ignore[assignment]
    presets = {}
    flavor = "odcombine"            # its src is odcombine's, file for file

    def plan(self, params) -> list[Step]:
        def span(a, b, step, n) -> str:
            given = [f"{k} {v:g}" for k, v in (("from", a), ("to", b), ("step", step),
                                                ("pixels", n)) if v is not None]
            return " ".join(given) or "all the frames cover"

        read, *rest = super().plan(params)
        return [read, Step("grid", f"x: {span(params.x1, params.x2, params.dx, params.nx)}; "
                                   f"y: {span(params.y1, params.y2, params.dy, params.ny)}",
                           why=WHY["grid"]),
                Step("resample", params.interptype, why=WHY["resample"]), *rest]

    def execute(self, params) -> TaskResult:
        from ..core import images
        from .irred import _target

        specs = images.expand(params.input)
        if not specs:
            advice.fail("No images to combine", "check the names given")
        self._text: list[str] = []
        self._names = [str(s) for s in specs]
        for group in params.input:                  # a name as it was typed, in the log
            for piece in images.split_list(group):
                found = images.expand(piece)
                if len(found) == 1 and str(found[0]) in self._names:
                    self._names[self._names.index(str(found[0]))] = piece
        order = _order(len(specs))
        self._names = [self._names[k] for k in order]
        self._shown = str(params.output)
        if params.sigmas:
            self._sigmas = str(params.sigmas)
            params = params.model_copy(update={"sigmas": _target(self._sigmas, "sigmas")})
        result = self._combine([specs[k] for k in order], params, _target(self._shown))
        found = {step.action: step for step in result.steps}
        found["grid"].measured = self._grid
        found["resample"].skipped = not self._moved
        if not self._moved:
            found["resample"].reason = "every frame is on the grid already"
        if params.logfile.strip() == "STDOUT":
            result.data["text"] = self._text
        elif params.logfile.strip():
            with open(params.logfile.strip(), "a", encoding="utf-8") as handle:
                handle.write("\n".join(self._text) + "\n")
        result.history = [line.replace("imcombine:", "lscombine:") for line in result.history]
        return result

    def _frames(self, specs, params):
        import numpy as np

        from ..core import images, iraffmt, lscombine, pixmask
        from ..core import transform as tr
        from .imgeom import _type
        from .irred import _real

        frames, masks, systems = [], [], []
        for spec in specs:
            data, header, var, quality = _real(spec)
            if data.ndim != 2:
                advice.fail(f"{spec} is not a 2-D image", "lscombine is for long-slit frames; "
                            "scombine and odcombine take extracted spectra")
            try:
                systems.append(tr.ImageWcs(header, data.shape[1], data.shape[0]))
            except (ValueError, np.linalg.LinAlgError) as error:
                advice.fail(f"{spec}: {error}", "its world system has to be linear, as "
                                                "transform leaves it")
            mask = None
            if params.masktype == "goodvalue" and str(header.get("BPM", "")).strip():
                mask = pixmask.read(str(header["BPM"]), header, data.shape,
                                    images.parse(spec).path.parent)
            frames.append((data, header, var, quality))
            masks.append(mask)
        if any(system.lw[2] for system in systems):
            advice.fail("A frame's axes are rotated against its world system",
                        "resample it with transform first")
        ends = [lscombine.axes(system) for system in systems]
        x = lscombine.common([e[0] for e in ends], params.x1, params.x2, params.dx, params.nx)
        y = lscombine.common([e[1] for e in ends], params.y1, params.y2, params.dy, params.ny)
        self._grid = {name: f"{iraffmt.g(a.w1)} to {iraffmt.g(a.w2)}, step {iraffmt.g(a.dw)}, "
                            f"{a.n} pixels" for name, a in (("x", x), ("y", y))}
        self._moved = lscombine.moves([e[0] for e in ends], x) or \
            lscombine.moves([e[1] for e in ends], y)
        if self._moved:
            done = [lscombine.resample(*frame, mask, system, x, y, params.interptype)
                    for frame, mask, system in zip(frames, masks, systems, strict=True)]
            empty = [n for n, d in zip(self._names, done, strict=True) if not d.reaches.any()]
            if empty:
                advice.fail(f"{', '.join(empty)}: no pixel falls on the output's grid",
                            "leave it out, or widen --x1, --x2, --y1 and --y2")
        else:
            done = [lscombine.Resampled(data, np.ones(data.shape, bool), header, var, quality,
                                        mask)
                    for (data, header, var, quality), mask in zip(frames, masks, strict=True)]
        self._done = done
        self._masks = [str(d.header.get("BPM", "")) if d.mask is not None and d.mask.any()
                       else None for d in done]
        return ([_kept(d.data, _type(spec)).astype(float)
                 for d, spec in zip(done, specs, strict=True)], [d.header for d in done])

    def _reaches(self, index: int, frame):
        return self._done[index].reaches

    def _raw_masks(self, kind, frames, headers, specs, params):
        return [d.mask for d in self._done]

    def _planes(self, specs, frames, where, shape, project):
        import numpy as np

        from ..core import dq

        qualities = np.zeros(shape, dq.DTYPE)
        variances = []
        for index, (d, spot) in enumerate(zip(self._done, where, strict=True)):
            plane = None if d.var is None else np.zeros(shape[1:])
            if spot is not None:
                qualities[index][spot[0]] = d.quality[spot[1]]
                if plane is not None:
                    plane[spot[0]] = d.var[spot[1]]
            variances.append(plane)
        return variances, qualities, [d.quality for d in self._done]

    def _log(self, specs, output, params, scaling, headers, geometry, nout, marked) -> str:
        from ..core import iraffmt, odcombine

        values = params.model_dump()
        for key in ("rdnoise", "gain", "snoise"):
            if not isinstance(values[key], str):
                values[key] = iraffmt.g(values[key])
        values |= {"statsec": params.statsec or "", "output": self._shown}
        if params.sigmas:
            values["sigmas"] = self._sigmas
        lead = " " if self._moved else "  "
        self._text = odcombine.log_lines(
            [f"{lead}{name:>21}" for name in self._names],
            self._masks if any(m is not None for m in self._masks) else [], values, scaling,
            geometry.offsets, getattr(geometry, "aligned", True), headers,
            [int(h.get("NCOMBINE", 1)) for h in headers],
            [float(h.get(params.exposure_key, 0.0) or 0.0) if params.exposure_key else 0.0
             for h in headers], nout, "LSCOMBINE")
        return ""
