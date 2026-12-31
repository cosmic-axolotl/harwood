"""Frames read out by several amplifiers: which part of the image each one read.

From iraf-community 2.18, noao/imred/quadred/src/quad: quadgeom, quadgeomred, qghdr2,
qguser, quadmerge, quadmap, quadjoin and quadsections. See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import advice
from .ccdsections import section

REVISION = "1.000 09Mar94 (Included amplifier geometry keywords)"
WINDOWS = ("datasec", "trimsec", "biassec", "reflect", "duplicate")
ROOTS = ("ASEC", "BSEC", "CSEC", "DSEC", "TSEC")
MAXAMPS = 4

#: x1, x2, y1, y2, from 1; None where the header has no such section.
Box = tuple[int, int, int, int]


@dataclass
class Amp:
    """One amplifier: its label, the part of the image it read (`ampsec`), and its data,
    trim and bias sections counted inside that part; `ccd` is the data's place on the
    chip. A phantom was not read: its part of the image is empty."""

    name: str
    left: bool
    lower: bool
    ampsec: Box
    data: Box
    trim: Box | None = None
    bias: Box | None = None
    ccd: Box | None = None
    phantom: bool = False

    @property
    def nx(self) -> int:
        return self.ampsec[1] - self.ampsec[0] + 1

    @property
    def ny(self) -> int:
        return self.ampsec[3] - self.ampsec[2] + 1

    @property
    def slices(self):
        x1, x2, y1, y2 = self.ampsec
        return slice(y1 - 1, y2), slice(x1 - 1, x2)

    def inside(self, box: Box | None) -> Box | None:
        """A section counted in this amplifier's part, counted in the whole image."""
        if box is None:
            return None
        x, y = self.ampsec[0] - 1, self.ampsec[2] - 1
        return box[0] + x, box[1] + x, box[2] + y, box[3] + y


@dataclass
class Geometry:
    nampsy: int
    nampsx: int
    nx: int
    ny: int
    amps: list[Amp] = field(default_factory=list)
    #: the image has been trimmed: no bias section left
    reduced: bool = False

    def describe(self) -> str:
        """What quadsplit and quadjoin log."""
        if (self.nampsx, self.nampsy) == (2, 2):
            return "Quad-readout image"
        if 2 in (self.nampsx, self.nampsy):
            return f"Dual-readout image: nampsx={self.nampsx} nampsy={self.nampsy}"
        return "Single-readout image"


def text(box: Box) -> str:
    return f"[{box[0]}:{box[1]},{box[2]}:{box[3]}]"


def _value(header, name: str, inst=None) -> str:
    found = inst.value(header, name.lower()) if inst is not None else header.get(name.upper())
    return "" if found is None else str(found).strip()


def _flat(header, name: str, default: Box, inst=None) -> Box:
    x1, x2, y1, y2, _, _ = section(_value(header, name, inst), *default)
    return x1, x2, y1, y2


def _counts(header, inst=None) -> tuple[int, int] | None:
    """NAMPSYX: the amplifiers along y and along x."""
    words = _value(header, "nampsyx", inst).split()
    if not words:
        return None
    try:
        ny, nx = int(words[0]), int(words[1])
    except (ValueError, IndexError):
        ny = nx = 0
    if ny < 1 or nx < 1:
        advice.fail(f"NAMPSYX is '{' '.join(words)}', which is not two counts",
                    "it holds the number of amplifiers along y and along x, as '2 2'; fix it "
                    "with harwood hedit")
    if ny * nx > MAXAMPS:
        advice.fail(f"NAMPSYX says {ny} by {nx} amplifiers, and this reads up to {MAXAMPS}",
                    "a mosaic with one extension for each amplifier goes through ccdproc, "
                    "extension by extension")
    return ny, nx


def readouts(header, inst=None) -> int:
    """How many amplifiers the header says the image was read with; 1 when it is silent."""
    counts = _counts(header, inst)
    if counts:
        return counts[0] * counts[1]
    return max(1, len(_value(header, "amplist", inst).split()))


def geometry(header, shape, inst=None, trimsec: str = "", biassec: str = "") -> Geometry:
    """The amplifiers of an image: from the sections the header gives for each of them, or
    else worked out from those of the whole image."""
    ny, nx = shape[-2:]
    names = _value(header, "amplist", inst).split()
    if "HDR_REV" in header or (names and f"ASEC{names[0]}" in header):
        if trimsec or biassec:
            advice.fail("this header has a trim and a bias section for each amplifier, so "
                        "one for the whole image has no place",
                        "leave --trimsec and --biassec out; --xtrim1, --ytrim1, --xskip1 and "
                        "the others move the margins of all of them")
        return _by_amplifier(header, nx, ny, names, inst)
    counts = _counts(header, inst) or (1, 1)
    if counts == (2, 1):
        advice.fail("the header gives sections for the whole image only, and with two "
                    "amplifiers one above the other they do not say what each one read",
                    "write the sections of each amplifier: AMPLIST '11 21' and ASEC11, "
                    "DSEC11, TSEC11, BSEC11, CSEC11 and the same for 21")
    if _done(header, "trim", inst):
        return _reduced(header, nx, ny, counts, inst)
    return _whole(header, nx, ny, counts, trimsec, biassec, inst)


def _done(header, flag: str, inst) -> bool:
    return inst.flag(header, flag) if inst is not None else flag.upper() in header


def _by_amplifier(header, nx: int, ny: int, names: list[str], inst) -> Geometry:
    """qghdr2: ASEC, DSEC, TSEC, BSEC and CSEC with each amplifier's label."""
    counts = _counts(header, inst)
    if not names and counts is not None:
        names = [f"{y}{x}" for y in range(1, counts[0] + 1) for x in range(1, counts[1] + 1)]
    names = sorted(names, key=_order)
    if len(names) > MAXAMPS:
        advice.fail(f"AMPLIST names {len(names)} amplifiers, and this reads up to {MAXAMPS}",
                    "a mosaic with one extension for each amplifier goes through ccdproc, "
                    "extension by extension")
    boxes = {}
    for name in names:
        default = (1, nx, 1, ny) if counts is None else (1, nx // counts[1], 1,
                                                         ny // counts[0])
        boxes[name] = _flat(header, f"ASEC{name}", default)
        x1, x2, y1, y2 = boxes[name]
        if x1 < 1 or y1 < 1 or x2 > nx or y2 > ny or x1 > x2 or y1 > y2:
            advice.fail(f"ASEC{name} is {text(boxes[name])}, outside this image of {nx} by "
                        f"{ny}", "the image was cut after it was read, or the keyword is "
                        "wrong: use the frame as it came, or fix it with harwood hedit")
    if counts is None:
        counts = (len({b[2] for b in boxes.values()}), len({b[0] for b in boxes.values()}))
    if counts[0] * counts[1] != len(names):
        advice.fail(f"the header names {len(names)} amplifiers ({' '.join(names)}) and "
                    f"arranges {counts[0]} by {counts[1]}",
                    "AMPLIST and NAMPSYX have to agree; fix them with harwood hedit")
    reduced = _done(header, "trim", inst)
    out = Geometry(*counts, nx, ny, reduced=reduced)
    cut = any(f"TSEC{name}" in header for name in names)
    for k, name in enumerate(names):
        a = boxes[name]
        d = _flat(header, f"DSEC{name}", a)
        amp = Amp(name, k % counts[1] == 0, k < counts[1], a, _within(d, a))
        amp.ccd = _flat(header, f"CSEC{name}", d)
        if f"TSEC{name}" in header:
            amp.trim = _within(_flat(header, f"TSEC{name}", d), a)
        elif not reduced and cut:
            amp.phantom = True
        elif not reduced:
            amp.trim = amp.data
        if f"BSEC{name}" in header:
            amp.bias = _within(_flat(header, f"BSEC{name}", (0, 0, 0, 0)), a)
        out.amps.append(amp)
    return out


def check_ccd(geo: Geometry, image: str) -> None:
    """Each amplifier's DSEC and CSEC of one size, said with the keywords of the image: the
    parts are given DATASEC and CCDSEC, which are not in it."""
    for amp in geo.amps:
        if amp.ccd is None:
            continue
        d, c = amp.data, amp.ccd
        nx, ny = d[1] - d[0], d[3] - d[2]
        if (nx, ny) != (c[1] - c[0], c[3] - c[2]):
            right = text((c[0], c[0] + nx, c[2], c[2] + ny))
            advice.fail(
                f"{image}: DSEC{amp.name} is {nx + 1} by {ny + 1} pixels and CSEC{amp.name}, "
                f"where they are on the detector, is {c[1] - c[0] + 1} by {c[3] - c[2] + 1}",
                f"one of the two is wrong. If it is CSEC{amp.name}, harwood hedit {image} "
                f"CSEC{amp.name} --value '{right}'")


def _within(box: Box, a: Box) -> Box:
    return box[0] - a[0] + 1, box[1] - a[0] + 1, box[2] - a[2] + 1, box[3] - a[2] + 1


def _grid(counts, sizes) -> list[tuple[str, bool, bool, Box]]:
    """The labels 11, 12, 21, 22 and the parts of an image cut in equal ones."""
    out = []
    for y in range(1, counts[0] + 1):
        for x in range(1, counts[1] + 1):
            out.append((f"{y}{x}", x == 1, y == 1,
                        ((x - 1) * sizes[0] + 1, x * sizes[0],
                         (y - 1) * sizes[1] + 1, y * sizes[1])))
    return out


def _whole(header, nx, ny, counts, trimsec, biassec, inst) -> Geometry:
    """quadgeom: DATASEC, TRIMSEC, BIASSEC and CCDSEC as if one amplifier had read it all,
    which each one gets its share of."""
    nampsy, nampsx = counts
    if nx % nampsx or ny % nampsy:
        advice.fail(f"the image is {nx} by {ny}, which {nampsx} by {nampsy} amplifiers do "
                    "not share evenly", "use the frame as it came from the detector, before "
                    "any cut")
    dx1, dx2, dy1, dy2 = _flat(header, "DATASEC", (1, nx, 1, ny), inst)
    tx1, tx2, ty1, ty2, _, _ = section(trimsec or _value(header, "trimsec", inst),
                                       dx1, dx2, dy1, dy2)
    bx1, bx2, by1, by2, _, _ = section(biassec or _value(header, "biassec", inst),
                                       dx2 + 1, nx, 1, ny)
    cx1, cx2, cy1, cy2 = _flat(header, "CCDSEC", (dx1, dx2, dy1, dy2), inst)
    out = Geometry(nampsy, nampsx, nx, ny)
    xdata, ydata = dx2 - dx1 + 1, dy2 - dy1 + 1
    txskip1 = tx1 - dx1
    if dx1 == 1 and dx2 == nx:
        # a DATASEC of the whole image does not say where the overscan starts: the trim is
        # taken to leave the same margin on both sides of the data
        dx2 = tx2 + txskip1
        xdata = dx2 - dx1 + 1
        cx2 = cx1 + xdata - 1
    txskip2, tyskip1, tyskip2 = dx2 - tx2, ty1 - dy1, dy2 - ty2
    xover = (nx - xdata) // nampsx
    bxskip1, bxskip2 = bx1 - dx2 - 1, nx - bx2
    byskip1, byskip2 = by1 - dy1, ny - by2
    xdata, ydata = xdata // nampsx, ydata // nampsy
    for name, left, lower, ampsec in _grid(counts, (nx // nampsx, ny // nampsy)):
        if left:
            d1, d2 = dx1, dx1 + xdata - 1
            t1, t2 = d1 + txskip1, d2
            b1, b2 = d2 + bxskip1 + 1, d2 + xover - bxskip2
            c1, c2 = cx1, cx1 + xdata - 1
            if nampsx == 1:
                t2 = d2 - txskip2       # IRAF leaves the right margin on
        else:
            b1, b2 = bxskip2 + 1, xover - bxskip1
            d1, d2 = xover + 1, xover + xdata
            t1, t2 = d1, d2 - txskip2
            c1, c2 = cx1 + xdata, cx2
        if lower:
            e1, e2 = dy1, dy1 + ydata - 1
            s1, v1 = e1 + tyskip1, e1 + byskip1
            s2, v2 = (e2 - tyskip2, e2 - byskip2) if nampsy == 1 else (e2, e2)
            f1, f2 = cy1, cy1 + ydata - 1
        else:
            e1, e2 = 1, ydata
            s1, v1 = 1, 1
            s2, v2 = e2 - tyskip2, e2 - byskip2
            f1, f2 = cy1 + ydata, cy2
        out.amps.append(Amp(name, left, lower, ampsec, (d1, d2, e1, e2), (t1, t2, s1, s2),
                            (b1, b2, v1, v2) if b1 <= b2 else None, (c1, c2, f1, f2)))
    return out


def _reduced(header, nx, ny, counts, inst) -> Geometry:
    """quadgeomred: a trimmed image, with AMPSEC and each label in the header."""
    out = Geometry(*counts, nx, ny, reduced=True)
    c = _flat(header, "CCDSEC", _flat(header, "DATASEC", (1, nx, 1, ny), inst), inst)
    boxes = {}
    for name, left, lower, _box in _grid(counts, (nx // counts[1], ny // counts[0])):
        if f"AMPSEC{name}" not in header and counts != (1, 1):
            advice.fail("this image was trimmed as a whole, and its header does not say "
                        "where each amplifier's part ends",
                        "start from the raw frame with harwood quadproc, which keeps ASEC11 "
                        "and the others up to date")
        a = _flat(header, f"AMPSEC{name}", (1, nx, 1, ny))
        size = (1, a[1] - a[0] + 1, 1, a[3] - a[2] + 1)
        boxes[name] = Amp(name, left, lower, a, size, size)
        x = c[0] if left else boxes[name[0] + "1"].ccd[1] + 1
        y = c[2] if lower else boxes["1" + name[1]].ccd[3] + 1
        boxes[name].ccd = (x, x + size[1] - 1, y, y + size[3] - 1)
    out.amps = list(boxes.values())
    return out


def margins(geo: Geometry, xskip1=None, xskip2=None, xtrim1=None, xtrim2=None, ytrim1=None,
            ytrim2=None) -> None:
    """qguser: the user's margins in place of the header's. The skips are at the two ends
    of the overscan, the first next to the data; the trims at the edges of the chip."""
    for amp in geo.amps:
        d, b = amp.data, amp.bias
        if amp.phantom or (xskip1 is None and xskip2 is None):
            continue
        x1, x2, y1, y2 = b if b is not None else (0, -1, d[2], d[3])
        if amp.left:
            x1 = x1 if xskip1 is None else d[1] + xskip1 + 1
            x2 = x2 if xskip2 is None else amp.nx - xskip2
        else:
            x1 = x1 if xskip2 is None else 1 + xskip2
            x2 = x2 if xskip1 is None else d[0] - xskip1 - 1
        if x1 > x2:
            advice.fail(f"nothing is left of the overscan of amplifier {amp.name}",
                        "give a smaller --xskip1 and --xskip2")
        amp.bias = (x1, x2, y1, y2)

    def edge(rows, value, corner, sign):
        if value is None:
            return
        for row in rows:
            amp = next((a for a in row if not a.phantom), None)
            if amp is not None and amp.trim is not None:
                box = list(amp.trim)
                box[corner] = amp.data[corner] + sign * value
                amp.trim = tuple(box)
                if box[0] > box[1] or box[2] > box[3]:
                    advice.fail(f"nothing is left of the data of amplifier {amp.name}",
                                "give smaller trims: they are counted in pixels")

    n = geo.nampsx
    lines = [geo.amps[k:k + n] for k in range(0, len(geo.amps), n)]
    columns = [geo.amps[k::n] for k in range(n)]
    edge(lines, xtrim1, 0, 1)
    edge([row[::-1] for row in lines], xtrim2, 1, -1)
    edge(columns, ytrim1, 2, 1)
    edge([column[::-1] for column in columns], ytrim2, 3, -1)


def overlap(geo: Geometry, amp: Amp, window: str, wanted: str = "") -> Box | None:
    """quadsect: the part of a section of the image that an amplifier read, or None. With
    reflect and duplicate the section, given for the first amplifier, is carried to the same
    place of the others, turned about as they read or not."""
    x1, x2, y1, y2, _, _ = section(wanted, 1, geo.nx, 1, geo.ny)
    x1, x2, y1, y2 = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
    if amp.phantom:
        return None
    own = {"biassec": amp.bias, "trimsec": amp.trim}.get(window, amp.data)
    if window == "trimsec" and geo.reduced:
        own = amp.data
    limits = amp.inside(own)
    if limits is None:
        return None
    if window in ("reflect", "duplicate"):
        first = geo.amps[0]
        origin = first.inside(first.data)
        xskip, yskip = x1 - origin[0], y1 - origin[2]
        xsize, ysize = x2 - x1, y2 - y1
        if window == "duplicate" or amp.left:
            x1 = limits[0] + xskip
        else:
            x1 = limits[1] - xskip - xsize
        if window == "duplicate" or amp.lower:
            y1 = limits[2] + yskip
        else:
            y1 = limits[3] - yskip - ysize
        x2, y2 = x1 + xsize, y1 + ysize
    box = max(x1, limits[0]), min(x2, limits[1]), max(y1, limits[2]), min(y2, limits[3])
    return box if box[0] <= box[1] and box[2] <= box[3] else None


# ------------------------------------------------------------------ headers

def piece_header(header, geo: Geometry, amp: Amp):
    """quadwritehdr: the image's header for one amplifier's part, with its sections by the
    names ccdproc reads, and without the other amplifiers'."""
    out = header.copy()
    for key, box in (("DATASEC", amp.data), ("TRIMSEC", amp.trim), ("BIASSEC", amp.bias),
                     ("CCDSEC", amp.ccd)):
        if box is None:
            out.remove(key, ignore_missing=True)
        else:
            out[key] = text(box)
    for other in geo.amps:
        if other is not amp:
            for root in ROOTS:
                out.remove(root + other.name, ignore_missing=True)
    return out


def _order(name: str):
    return (0, int(name), "") if name.isdigit() else (1, 0, name)


def assemble(names: list[str], shapes: list[tuple[int, int]], headers: list) -> Geometry:
    """quadreadhdr and quadmerge: the parts put side by side again, in the order of their
    labels and as many along x as NAMPSYX says."""
    counts = _counts(headers[0])
    if counts is None or (counts[0] * counts[1] != len(names) and "AMPLIST" not in headers[0]):
        counts = (len({n[:-1] for n in names}), len({n[-1:] for n in names}))
    nampsy, nampsx = counts
    order = sorted(range(len(names)), key=lambda k: _order(names[k]))
    if len(names) != nampsx * nampsy:
        advice.fail(f"the parts {', '.join(sorted(names))} do not make a whole image",
                    "each amplifier's part has to be there, as quadsplit wrote it")
    grid = [order[k:k + nampsx] for k in range(0, len(order), nampsx)]
    widths = [shapes[k][1] for k in grid[0]]
    heights = [shapes[row[0]][0] for row in grid]
    for j, row in enumerate(grid):
        for i, k in enumerate(row):
            if shapes[k] != (heights[j], widths[i]):
                advice.fail(f"part {names[k]} is {shapes[k][1]} by {shapes[k][0]}, and beside "
                            f"the others it should be {widths[i]} by {heights[j]}",
                            "the parts were not trimmed alike: start again from quadsplit")
    out = Geometry(nampsy, nampsx, sum(widths), sum(heights))
    for j, row in enumerate(grid):
        for i, k in enumerate(row):
            ny, nx = shapes[k]
            x, y = sum(widths[:i]), sum(heights[:j])
            header = headers[k]
            data = _flat(header, "DATASEC", (1, nx, 1, ny))
            amp = Amp(names[k], i == 0, j == 0, (x + 1, x + nx, y + 1, y + ny), data)
            amp.ccd = _flat(header, "CCDSEC", data) if "CCDSEC" in header else None
            if "TRIMSEC" in header:
                amp.trim = _flat(header, "TRIMSEC", data)
            if "BIASSEC" in header:
                amp.bias = _flat(header, "BIASSEC", (data[1] + 1, nx, 1, ny))
            out.amps.append(amp)
    return out


def joined_header(header, geo: Geometry, trimmed: bool):
    """quadjoinhdr2: the first part's header made the whole image's: where each amplifier
    is, and while the image is not trimmed what its sections are."""
    out = header.copy()
    if "HDR_REV" not in out:
        out["HDR_REV"] = REVISION
    out["NAMPSYX"] = f"{geo.nampsy} {geo.nampsx}"
    out["AMPLIST"] = " ".join(amp.name for amp in geo.amps)
    for amp in geo.amps:
        out["ASEC" + amp.name] = text(amp.ampsec)
        for root, box in (("BSEC", amp.inside(amp.bias)), ("CSEC", amp.ccd),
                          ("DSEC", amp.inside(amp.data)), ("TSEC", amp.inside(amp.trim))):
            if trimmed or box is None:
                out.remove(root + amp.name, ignore_missing=True)
            else:
                out[root + amp.name] = text(box)
    for key in ("BIASSEC", "DATASEC", "TRIMSEC", "CCDSEC"):
        out.remove(key, ignore_missing=True)
    first, last = geo.amps[0].ccd, geo.amps[-1].ccd
    if trimmed and first and last:
        out["CCDSEC"] = text((first[0], last[1], first[2], last[3]))
    return out
