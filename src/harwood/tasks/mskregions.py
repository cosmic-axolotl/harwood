"""proto.mskregions: a mask from a list of regions, one a line."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult

WHY = {
    "regions": "One region a line, painted in order over what is there: where two overlap, "
               "the later one's value stays.",
    "number": "Each region with its own value tells them apart afterwards: mimstatistics or "
              "an expression can take one of them.",
    "expression": "A line with a parenthesis is an expression, true at the pixels to mark. p "
                  "is the mask as the lines before left it.",
    "size": "A mask has the size of the image it is for, and takes its header.",
}


class MskRegionsParams(TaskParams):
    regions: str = Field(..., description="Files of regions, one region a line: circle x y r, "
                                          "box x1 y1 x2 y2, polygon x1 y1 x2 y2 ... One file "
                                          "for all the masks, or one for each.",
                         json_schema_extra={"positional": True})
    masks: str = Field(..., description="The masks to make; .pl is added if not there.",
                       json_schema_extra={"positional": True})
    refimages: str = Field("", description="An image for each mask: its size and its header.",
                           json_schema_extra={"positional": True})
    dims: str = Field("512,512", description="The masks' axes with no image to refer to.")
    depth: int = Field(0, ge=0, description="The masks' depth in bits, up to and by default "
                                            "27.")
    regnumber: Literal["constant", "number"] = Field(
        "constant", description="The same value for every region, or one more for each.")
    regval: int = Field(1, ge=0, description="The value of the first region.")
    exprdb: str = Field("none", description="A file of macros for the expressions.")
    append: bool = Field(False, description="Add the regions to a mask that exists.")
    verbose: bool = Field(True, description="Say what is being made.")


def _painted(line: str, shape):
    """The pixels of a region described in words, or None."""
    import numpy as np

    from ..core import mskraster
    from .astutil import scan_doubles
    from .proto import _decode_ranges, _in_ranges

    words = line.split(None, 1)
    name = mskraster.name_of(words[0]) if words else None
    if name is None:
        return None
    rest = words[1] if len(words) > 1 else ""
    if name in ("columns", "lines"):
        if not rest:
            return None
        out = np.zeros(shape, bool)
        try:
            ranges = _decode_ranges(rest.split()[0], 1)
        except ValueError:
            return None
        size = shape[1] if name == "columns" else shape[0]
        chosen = [k - 1 for k in range(1, size + 1) if _in_ranges(ranges, k)]
        out[(slice(None), chosen) if name == "columns" else chosen] = True
        return out
    numbers = scan_doubles(rest)
    if name in mskraster.NUMBERS:
        if len(numbers) < mskraster.NUMBERS[name]:
            return None
        return mskraster.region(shape, name, numbers[:mskraster.NUMBERS[name]])
    extra = 1 if name == "pannulus" else 0
    vertices = min((len(numbers) - extra) // 2, mskraster.MAX_VERTICES)
    if vertices < 3:
        return None
    return mskraster.region(shape, name, numbers[:extra + 2 * vertices])


def _expression(text: str, data, header, value: int, limit: int):
    """me_rgmask: the mask after the lines where the expression is true take the value."""
    import numpy as np

    from ..core import evvexpr, imexpr
    from .proto import _region_function

    expression = evvexpr.Expression(f"({text}) ? {value} : p")
    lines = data.reshape(-1, data.shape[-1])
    out = np.zeros_like(lines)
    axlen, npix = list(reversed(data.shape)), data.shape[-1]
    for at, pixels in enumerate(lines):
        place = [1, *(int(v) + 1 for v in reversed(np.unravel_index(at, data.shape[:-1])))]

        def getop(name, pixels=pixels, place=place):
            if name == "p":
                return evvexpr.Op(evvexpr.INT, pixels.astype(np.int32))
            if name.startswith("p.") and header is not None:
                return imexpr._keyword(header, name[2:], name)
            if len(name) == 1 and name.isupper():
                axis = ord(name) - ord("I")
                if axis == 0:
                    return evvexpr.Op(evvexpr.INT, np.arange(1, npix + 1, dtype=np.int32))
                here = place[axis] if 0 < axis < len(place) else 1
                return evvexpr.Op(evvexpr.INT, np.full(npix, here, np.int32))
            return None

        def ufcn(name, args, place=place):
            return _region_function(name, args, npix, place[1] if len(place) > 1 else 1, axlen)

        found = expression.evaluate(getop, False, ufcn)
        if found.type in (evvexpr.REAL, evvexpr.DOUBLE, evvexpr.CHAR):
            raise evvexpr.ExprError("a region is true or false")
        if found.length:        # with none, IRAF clears the line
            out[at] = np.asarray(found.value[:npix], np.int64) & limit
    return out.reshape(data.shape)


@register
class MskRegions(Task[MskRegionsParams]):
    """IRAF's mskregions, from pkg/proto/maskexpr/t_mskregions.x (core/mskraster.py says how
    the regions are painted, and where it is not as IRAF)."""

    name = "mskregions"
    package = "proto"
    description = "A pixel mask from a list of circles, boxes, polygons and other regions."
    Params = MskRegionsParams

    def _lists(self, params):
        from ..core import images

        files = images.split_list(params.regions)
        masks = [m if m.endswith(".pl") else m + ".pl"
                 for m in images.split_list(params.masks)]
        refs = images.split_list(params.refimages) if params.refimages.strip() else []
        if len(files) > 1 and len(files) != len(masks):
            advice.fail("The regions and mask list have different sizes",
                        "give one file for all the masks, or one for each")
        if refs and len(refs) != len(masks):
            advice.fail("The reference image and mask lists are not the same size",
                        "give one image for each mask, or none")
        for file in files:
            if not Path(file).is_file():
                advice.fail(f"Cannot open file ({file})", "check the name of the regions file",
                            FileNotFoundError)
        return files, masks, refs

    def plan(self, params: MskRegionsParams) -> list[Step]:
        files, masks, refs = self._lists(params)
        steps = [Step("size", ", ".join(refs) if refs else params.dims, why=WHY["size"]),
                 Step("regions", ", ".join(files), why=WHY["regions"])]
        if any("(" in Path(f).read_text(encoding="utf-8", errors="replace") for f in files):
            steps.append(Step("expressions", params.exprdb if params.exprdb != "none" else "",
                              why=WHY["expression"]))
        if params.regnumber == "number":
            steps.append(Step("values", f"{params.regval}, {params.regval + 1}, ...",
                              why=WHY["number"]))
        return [*steps, Step("write", ", ".join(masks))]

    def _start(self, target: Path, ref, params):
        """The mask before the regions: the one there, or zeros."""
        import numpy as np

        from ..core import images

        if target.exists():
            data, header = images.read(images.parse(str(target)))
            return data.astype(np.int64), header
        if ref is None:
            axes = [int(n) for n in params.dims.replace(",", " ").split()]
            if not axes or min(axes) < 1:
                advice.fail(f"no axes in --dims '{params.dims}'", "write them as 2048,1024")
            return np.zeros(tuple(reversed(axes)), np.int64), None
        spec = images.parse(ref)
        if not spec.path.exists():
            advice.fail(f"Cannot open reference image {ref} for mask {target}",
                        "check the name of the image", FileNotFoundError)
        data, header = images.read(spec)
        return np.zeros(data.shape, np.int64), images.forget_limits(header.copy())

    def execute(self, params: MskRegionsParams) -> TaskResult:
        from ..core import evvexpr, imexpr, plio

        files, masks, refs = self._lists(params)
        steps = self.plan(params)
        macros = None if params.exprdb in ("none", "") else imexpr.read_macros(params.exprdb)
        limit = 2 ** (min(params.depth, 27) if params.depth else 27) - 1
        said, warnings, written, rows = [], [], [], []
        for k, name in enumerate(masks):
            target, ref = Path(name), refs[k] if refs else None
            if target.exists() and not params.append:
                said.append(f"Mask {name} already exists")
                warnings.append(advice.warn(f"{name} exists, and was left as it is",
                                            "add the regions to it with --append, or delete "
                                            "it"))
                continue
            file = files[min(k, len(files) - 1)]
            data, header = self._start(target, ref, params)
            said.append(f"Creating mask {name}" + (f" using reference image {ref}" if ref
                                                   else ""))
            said.append(f"    Using regions file {file}")
            plane = data.reshape(-1, *data.shape[-2:])[0] if data.ndim > 1 else data[None]
            value, done = params.regval, 0
            lines = Path(file).read_text(encoding="utf-8", errors="replace").splitlines()
            for number, line in enumerate(lines, 1):
                good = True
                if "(" in line:
                    text = line if macros is None else \
                        imexpr.spaced(imexpr.expand(line, macros))
                    try:
                        data[...] = _expression(text, data, header, value, limit)
                    except evvexpr.ExprError:
                        good = False
                else:
                    pixels = _painted(line, plane.shape)
                    good = pixels is not None
                    if good:
                        plane[pixels] = value & limit
                if not good:
                    said.append(f"    Region {number} cannot be decoded")
                    if line.strip() and not line.lstrip().startswith("#"):
                        warnings.append(advice.warn(
                            f"{file}, line {number} is not a region: {line.strip()}",
                            "write it as circle x y r, box x1 y1 x2 y2 ..., see harwood help"))
                done += good
                value += params.regnumber == "number"
            written.append(plio.write(target, plio.from_array(data), header=header))
            rows.append({"mask": name, "regions": done, "pixels": int((data != 0).sum())})
        return TaskResult(data={"rows": rows}, stdout=said if params.verbose else None,
                          warnings=warnings, outputs=written, steps=steps)
