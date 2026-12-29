"""IRAF's nproto.iralign, irmatch1d and irmatch2d, noao/nproto/ir/iralign.x, irlinks.x,
irmatch1d.x and irmatch2d.x: the frames of an irmosaic grid moved until they overlap as they
do in the sky, and their levels matched there.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.

Not IRAF's:

- The last one to three lines of a frame, when that is what is left over sixteens. IRAF does
  not read them (their interpolant is still the one before, sixteen lines below) and writes
  other lines of the frame there.
- A frame with no link takes the average shift of its own row (or column) of the grid, and
  where that has none the median of the others. IRAF, with frames placed by rows, asks the
  wrong row whether it has any.
- With no link at all along one of the grid's axes IRAF moves the frames by INDEF, off the
  image; here that is refused.
- irmatch1d with the first frame of a row (or column) out of --match: IRAF subtracts its INDEF
  and leaves the rest of the row unmatched; here they are matched through it, as the frames
  after any other one left out are.
- irmatch2d on a raster of more than three rows (or columns): IRAF doubles the step from
  one to the next where it should add, and from the fourth on the levels are wrong.
- The levels are compared on the same piece of sky. IRAF forgets the gap irmosaic leaves
  between frames (one pixel, unless told otherwise) and compares pieces that far apart: with
  stars in them the medians are not of the same thing.
- Frames that irmosaic made overlap go where the stars say. IRAF takes the gap off the shifts
  and not the overlap, and leaves them that many pixels away.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from . import advice, gtools, iraffmt, irmosaic, msi

f32 = np.float32
NYOUT, NMARGIN = 16, 4
INTERPOLANTS = ("nearest", "linear", "poly3", "poly5", "spline3")


def nint(x) -> int:
    x = float(x)
    return int(np.floor(x + 0.5)) if x >= 0 else -int(np.floor(-x + 0.5))


# --------------------------------------------------------------- the database


@dataclass
class Grid:
    """ir_dtrparams and ir_params: irmosaic's grid, and the frame the others move to."""

    ncols: int
    nrows: int
    nx: int
    ny: int
    xoverlap: int
    yoverlap: int
    corner: str
    column: bool
    raster: bool
    oval: float
    xr: int = 1
    yr: int = 1
    xref: int = 0
    yref: int = 0

    def __len__(self) -> int:
        return self.nx * self.ny

    @property
    def strip(self) -> int:
        """How many frames follow one another before the next row (or column)."""
        return self.ny if self.column else self.nx

    def place(self, num: int) -> tuple[int, int]:
        return irmosaic.indices(num, self.nx, self.ny, self.corner, self.column, self.raster)


def read_grid(lines: list[str], names: list[str]) -> Grid:
    """The last record of the mosaic, by the first of `names` that the database has."""
    records: dict[str, dict[str, str]] = {}
    here: dict[str, str] = {}
    for line in lines:
        words = line.split(None, 1)
        if not words or words[0].startswith("#"):
            continue
        value = words[1].strip() if len(words) > 1 else ""
        if words[0] == "begin":
            here = records[value] = {}
        else:
            here.setdefault(words[0], value)
    found = next((records[n] for n in names if n in records), None)
    if found is None:
        has = ", ".join(records) or "none"
        advice.fail(f"Database record not found: {names[0]} (the database has: {has})",
                    "give the mosaic by the name it was given to irmosaic, and the "
                    "database irmosaic wrote")
    try:
        numbers = {key: int(found[key]) for key in ("ncols", "nrows", "nxsub", "nysub",
                                                    "nxoverlap", "nyoverlap")}
        oval = float(found["oval"])
    except (KeyError, ValueError) as error:
        advice.fail(f"Database field not found: {error}",
                    "give a database that irmosaic wrote")
    corner = found.get("corner", "")
    return Grid(numbers["ncols"], numbers["nrows"], numbers["nxsub"], numbers["nysub"],
                numbers["nxoverlap"], numbers["nyoverlap"],
                corner if corner in irmosaic.CORNERS else "ll",
                found.get("order", "").startswith("column"),
                found.get("raster", "").startswith("yes"), oval)


# ----------------------------------------------------------------- the shifts


@dataclass
class Links:
    """The shift of each frame against the one next to it, [column, row] of the grid from 0:
    along the rows (xr, yr) and up the columns (xc, yc)."""

    xr: np.ndarray
    yr: np.ndarray
    xc: np.ndarray
    yc: np.ndarray
    nshifts: int = 0
    ignored: list[int] = field(default_factory=list)      # lines of the file


def _numbers(line: str, count: int) -> list[float | None]:
    """gargr's, up to the first that is not a number."""
    scan = gtools.Scan(line, [0.0])
    out: list[float | None] = []
    for _ in range(count):
        value = scan.r()
        if scan.n <= len(out):
            break
        out.append(value)
    return out


def _toward(value: int, reference: int) -> int:
    return (value < reference) - (value > reference)


def _side_by_side(d, overlap: int):
    """What two frames would be apart with neither the gap nor the overlap irmosaic gave
    them, which is how `frames` starts."""
    if d == 0:
        return d
    return f32(d - f32(overlap)) if d < 0 else f32(d + f32(overlap))


def read_links(lines: list[str], grid: Grid) -> Links:
    """ir_decode_shifts and ir_links: pairs of lines, the same star in two frames."""
    shape = (grid.nx, grid.ny)
    sums = np.zeros((4, *shape), f32)
    nrow, ncol = np.zeros(shape, int), np.zeros(shape, int)
    links = Links(*sums)
    xsize, ysize = grid.ncols - grid.xoverlap, grid.nrows - grid.yoverlap

    def frame(x, y, line):
        i, j = -(-int(x) // xsize), -(-int(y) // ysize)
        if not (1 <= i <= grid.nx and 1 <= j <= grid.ny):
            advice.fail(f"line {line} of the coordinates, {iraffmt.g(float(x))} "
                        f"{iraffmt.g(float(y))}, is not on the mosaic",
                        "give the stars' pixels as they are in the mosaic")
        return i, j

    first = None
    for number, line in enumerate(lines, start=1):
        values = _numbers(line, 2)
        if len(values) != 2 or None in values:
            continue
        point = tuple(f32(v) for v in values)
        if first is None:
            first = (point, frame(*point, number), number)
            continue
        (one, (i1, j1), start), first = first, None
        two, (i2, j2) = point, frame(*point, number)
        far1 = (i1 - grid.xr) ** 2 + (j1 - grid.yr) ** 2
        far2 = (i2 - grid.xr) ** 2 + (j2 - grid.yr) ** 2
        if far1 == far2 or (i1 != i2 and j1 != j2):
            links.ignored.append(start)
            continue
        up = i1 == i2                       # one above the other
        if far1 < far2:
            one, two, i1, j1 = two, one, i2, j2
        dx, dy = f32(two[0] - one[0]), f32(two[1] - one[1])
        if up:
            ncol[i1 - 1, j1 - 1] += 1
            links.xc[i1 - 1, j1 - 1] += dx
            links.yc[i1 - 1, j1 - 1] += _side_by_side(dy, grid.yoverlap)
        else:
            nrow[i1 - 1, j1 - 1] += 1
            links.xr[i1 - 1, j1 - 1] += _side_by_side(dx, grid.xoverlap)
            links.yr[i1 - 1, j1 - 1] += dy
        links.nshifts += 1
    if not links.nshifts:
        advice.fail("There are no legal shifts in the coords file.",
                    "give pairs of lines, the same star in two frames that are next to "
                    "each other in the mosaic")
    for n, x, y, size, axis in ((nrow, links.xr, links.yr, grid.nx, "x"),
                                (ncol, links.xc, links.yc, grid.ny, "y")):
        if not n.any():
            if size > 1:
                advice.fail(f"no pair of coordinates ties two frames along {axis}",
                            f"add a star seen in two frames that are neighbours along {axis}, "
                            "or use --alignment shifts")
            continue
        _fill(grid, n, x, y)
    return links


def _fill(grid: Grid, n, x, y) -> None:
    """The averages, and a guess for the frames that no pair of lines mentions."""
    has = n > 0
    for a in (x, y):
        a[has] = (a[has] / n[has].astype(f32)).astype(f32)
    # One strip is a row of the grid, or a column when frames were placed by columns.
    strips = grid.nx if grid.column else grid.ny
    averages = []
    for k in range(strips):
        cut = (k, slice(None)) if grid.column else (slice(None), k)
        count = int(has[cut].sum())
        total = [f32(0), f32(0)]
        for m, a in enumerate((x, y)):
            for value in a[cut][has[cut]]:
                total[m] = f32(total[m] + abs(value))
        averages.append([f32(t / f32(count)) for t in total] if count else None)
    known = np.array([a for a in averages if a is not None], f32)
    middle = [irmosaic.median(known[:, m]) for m in (0, 1)]
    for i in range(grid.nx):
        for j in range(grid.ny):
            if not has[i, j]:
                level = averages[i if grid.column else j] or middle
                x[i, j] = f32(_toward(i + 1, grid.xr)) * level[0]
                y[i, j] = f32(_toward(j + 1, grid.yr)) * level[1]


def even_links(grid: Grid, xshift: float, yshift: float) -> Links:
    """ir_clinks: one shift between columns and one between rows."""
    zero = np.zeros((grid.nx, grid.ny), f32)
    links = Links(zero.copy(), zero.copy(), zero.copy(), zero.copy(), 1)
    for i in range(grid.nx):
        links.xr[i] = f32(_toward(i + 1, grid.xr)) * abs(f32(xshift))
    for j in range(grid.ny):
        links.yc[:, j] = f32(_toward(j + 1, grid.yr)) * abs(f32(yshift))
    return links


def total_shift(links: Links, grid: Grid, i: int, j: int) -> tuple[np.float32, np.float32]:
    """ir_mkshift: the links added up from the frame at (i, j) to the reference."""

    def steps(k, reference):
        return range(k, reference) if k < reference else range(reference + 1, k + 1)

    if grid.column:
        path = [(links.xc, links.yc, i, k) for k in steps(j, grid.yr)]
        path += [(links.xr, links.yr, k, grid.yr) for k in steps(i, grid.xr)]
    else:
        path = [(links.xr, links.yr, k, j) for k in steps(i, grid.xr)]
        path += [(links.xc, links.yc, grid.xr, k) for k in steps(j, grid.yr)]
    dx = dy = f32(0)
    for x, y, a, b in path:
        dx, dy = f32(dx + x[a - 1, b - 1]), f32(dy + y[a - 1, b - 1])
    return dx, dy


def read_shifts(lines: list[str], grid: Grid) -> list[tuple]:
    """ir_flinks: x, y and what is added (None: nothing), a line for each frame."""
    out: list[tuple] = []
    for line in lines:
        if len(out) == len(grid):
            break
        values = _numbers(line, 3)
        if len(values) < 2 or None in values[:2]:
            continue
        level = values[2] if len(values) > 2 else 0.0
        out.append((f32(values[0]), f32(values[1]), None if level is None else f32(level)))
    if len(out) < len(grid):
        advice.fail(f"There are fewer shifts than subrasters: {len(out)}, and "
                    f"{len(grid)} frames",
                    "give a line with the x and y shifts of each frame, in the order "
                    "they were placed")
    return out


# ----------------------------------------------------------------- the levels


@dataclass
class Frame:
    """One frame: where it is in the mosaic, its shift, and where that takes it."""

    c1: int
    c2: int
    l1: int
    l2: int
    dx: np.float32
    dy: np.float32
    oc1: int
    oc2: int
    ol1: int
    ol2: int


def frames(grid: Grid, shifts: list[tuple]) -> list[Frame]:
    """ir_shifts and ir_fshifts. The frames side by side, with neither gap nor overlap, and
    then their shifts."""
    xsize, ysize = grid.ncols - grid.xoverlap, grid.nrows - grid.yoverlap
    c1ref = (grid.xr - 1) * xsize + 1 + grid.xref
    l1ref = (grid.yr - 1) * ysize + 1 + grid.yref
    out = []
    for num, (dx, dy) in enumerate(shifts, start=1):
        i, j = grid.place(num)
        c1, l1 = 1 + (i - 1) * xsize, 1 + (j - 1) * ysize
        oc1 = c1ref + (i - grid.xr) * grid.ncols + nint(dx)
        ol1 = l1ref + (j - grid.yr) * grid.nrows + nint(dy)
        out.append(Frame(c1, c1 + grid.ncols - 1, l1, l1 + grid.nrows - 1, dx, dy,
                         oc1, oc1 + grid.ncols - 1, ol1, ol1 + grid.nrows - 1))
    return out


def _landing(f: Frame, grid: Grid) -> tuple[int, int]:
    """Where the first pixel of a frame lands, for the comparison of levels."""
    return f.oc1, f.ol1


def _step(data, grid: Grid, before: Frame, after: Frame):
    """The medians of the two frames where they overlap; None where they do not."""
    at = [_landing(f, grid) for f in (before, after)]
    c1, l1 = (max(at[0][k], at[1][k]) for k in (0, 1))
    c2 = min(at[0][0], at[1][0]) + grid.ncols
    l2 = min(at[0][1], at[1][1]) + grid.nrows
    if c1 >= c2 or l1 >= l2:
        return None
    return tuple(irmosaic.median(data[f.l1 - 1 + l1 - line:f.l1 - 1 + l2 - line,
                                      f.c1 - 1 + c1 - column:f.c1 - 1 + c2 - column])
                 for f, (column, line) in zip((before, after), at, strict=True))


def match_along(data, grid: Grid, places: list[Frame], wanted: set[int]):
    """ir_m1match: each frame to the one placed before it, and the first of a row (or
    column) to the first of the one before. The level added to each, None for the frames
    left as they are, and the frames whose neighbour does not overlap them."""
    level = [f32(0)] * len(grid)
    apart = []
    dif = f32(0)
    for n in range(1, len(grid)):
        turn = not grid.raster and grid.strip > 1 and n % grid.strip == 0
        before = n - grid.strip if turn else n - 1
        if turn:
            dif = f32(-level[before])
        found = _step(data, grid, places[before], places[n])
        if found is None:
            apart.append(n + 1)
            continue
        old, new = found
        dif = f32(f32(dif + new) - old)
        level[n] = f32(f32(level[before] - new) + old) if turn else f32(-dif)
    return [v if n in wanted else None for n, v in enumerate(level, start=1)], apart


def match_both(data, grid: Grid, places: list[Frame], wanted: set[int]):
    """ir_m2match: along each row (or column) in the order the frames were placed, and then
    across them."""
    level = [f32(0) if n in wanted else None for n in range(1, len(grid) + 1)]
    if not wanted:
        return level, []
    apart = set()
    strip, total = grid.strip, len(grid)
    # With one frame to a strip IRAF goes along all of them here, and again below.
    along_it = strip if strip > 1 else total
    for start in range(0, total, along_it):
        dif = f32(0)
        for n in range(start + 1, start + along_it):
            found = _step(data, grid, places[n - 1], places[n])
            if found is None:
                apart.add(n + 1)
                continue
            dif = f32(f32(dif + found[1]) - found[0])
            if level[n] is not None:
                level[n] = f32(level[n] - dif)
    for start in range(strip):
        across = [(k * strip + (strip - 1 - start if grid.raster and k % 2 else start))
                  for k in range(total // strip)]
        tdif = f32(0)
        # A frame's own level along the row, before this pass moves it.
        along = [f32(0) if level[n] is None else level[n] for n in across]
        for k in range(1, len(across)):
            n = across[k]
            found = _step(data, grid, places[across[k - 1]], places[n])
            if found is None:
                apart.add(n + 1)
                continue
            old, new = found
            tdif = f32(f32(f32(f32(tdif + new) + along[k]) - old) - along[k - 1])
            if level[n] is not None:
                level[n] = f32(level[n] - tdif)
    return level, sorted(apart)


# ----------------------------------------------------------------- the pixels


def trims(text: str, grid: Grid) -> tuple[int, int, int, int]:
    """ir_decode_section: how many columns to leave out at the left and the right, and lines
    below and above."""
    if not text.strip():
        return 0, 0, 0, 0
    part = r"\s*(?:([+-]?\d+)\s*(?::\s*([+-]?\d+))?)\s*"
    found = re.fullmatch(rf"\s*\[{part},{part}\]\s*", text)
    if not found:
        advice.fail(f"--trimlimits {text}: not [left:right,below:above]",
                    "give how many pixels to leave out at each side: '[2:2,1:1]'")
    a, b, c, d = found.groups()
    out = tuple(max(0, int(v)) for v in (a, b or a, c, d or c))
    if out[0] + out[1] >= grid.ncols or out[2] + out[3] >= grid.nrows:
        advice.fail(f"--trimlimits {text} leaves nothing of frames of {grid.ncols} x "
                    f"{grid.nrows} pixels",
                    "it is how many pixels to leave out at each side, not a section")
    return out


def _resampled(pixels, kind: str, c1: int, l1: int, ncols: int, nlines: int, dx, dy):
    """The part of a frame that begins at (c1, l1), from 0, moved by a fraction of a pixel:
    sixteen lines at a time, each interpolated in what it needs and four pixels more."""
    nrows = pixels.shape[0]
    left = max(0, c1 - NMARGIN)
    cut = pixels[:, left:min(pixels.shape[1], c1 + ncols + NMARGIN)]
    out = np.empty((nlines, ncols), f32)
    width = f32(cut.shape[1])
    x = np.clip(np.arange(1, ncols + 1).astype(f32) + f32(c1 - left) - dx, f32(1), width)
    for start in range(0, nlines, NYOUT):
        count = min(NYOUT, nlines - start)
        low = max(0, l1 + start - NMARGIN)
        high = min(nrows, l1 + start + count + NMARGIN)
        fit = msi.msifit(kind, cut[low:high])
        for k in range(count):
            y = min(max(f32(f32(k + 1 + l1 + start - low) - dy), f32(1)), f32(high - low))
            out[start + k] = msi.msivector(fit, x, np.full(ncols, y, f32))
    return out


def _weights(kind: str, dx, dy) -> list[tuple[int, int, float]]:
    """What each neighbour counts for in a moved pixel: (columns, lines, weight)."""
    size, middle = 21, 10
    impulse = np.zeros((size, size), f32)
    impulse[middle, middle] = 1
    fit = msi.msifit(kind, impulse)
    at = np.arange(1, size + 1).astype(f32)
    out = []
    for dj in range(-6, 7):
        row = msi.msivector(fit, at - dx, np.full(size, f32(middle + 1 - dj) - dy, f32))
        out += [(di, dj, float(row[middle - di])) for di in range(-6, 7)
                if abs(row[middle - di]) > 1e-4]
    return out


def _neighbours(plane, c1, l1, ncols, nlines, di, dj):
    """A plane's pixels di columns and dj lines from each of a part's; the edge repeats."""
    lines = np.clip(np.arange(l1, l1 + nlines) + dj, 0, plane.shape[0] - 1)
    columns = np.clip(np.arange(c1, c1 + ncols) + di, 0, plane.shape[1] - 1)
    return plane[np.ix_(lines, columns)]


@dataclass
class Aligned:
    pixels: np.ndarray
    var: np.ndarray | None
    quality: np.ndarray | None
    said: list[str]
    missing: list[int]                      # frames that fell off the image


def align(data, var, quality, grid: Grid, places: list[Frame], level: list | None,
          kind: str, trim: tuple[int, int, int, int], shape: tuple[int, int],
          names: tuple[str, str], no_data: int = 0) -> Aligned:
    """ir_subalign: every frame on its new place, the later ones on top. `level`: what to
    add to each, or None to add nothing."""
    height, width = shape
    out = np.full(shape, f32(grid.oval), f32)
    out_var = None if var is None else np.zeros(shape, f32)
    out_quality = None if quality is None else np.full(shape, no_data, quality.dtype)
    said, missing = [], []
    for num, f in enumerate(places, start=1):
        left, right = max(1 - f.oc1, trim[0]), max(f.oc2 - width, trim[1])
        below, above = max(1 - f.ol1, trim[2]), max(f.ol2 - height, trim[3])
        ncols, nlines = grid.ncols - left - right, grid.nrows - below - above
        if ncols < 1 or nlines < 1:
            missing.append(num)
            continue
        dx, dy = f32(f.dx - nint(f.dx)), f32(f.dy - nint(f.dy))
        c1, l1 = f.oc1 + left, f.ol1 + below
        there = np.s_[l1 - 1:l1 - 1 + nlines, c1 - 1:c1 - 1 + ncols]
        here = np.s_[f.l1 - 1:f.l2, f.c1 - 1:f.c2]
        pixels = _resampled(data[here], kind, left, below, ncols, nlines, dx, dy)
        add = level[num - 1] if level is not None else f32(0)
        if level is not None and add is not None:
            pixels = pixels + add
        out[there] = pixels
        if var is not None:
            out_var[there] = sum(
                f32(w * w) * _neighbours(var[here], left, below, ncols, nlines, di, dj)
                for di, dj, w in _weights(kind, dx, dy))
        if quality is not None:
            near = np.zeros((nlines, ncols), quality.dtype)
            for di, dj, _ in _weights("nearest" if kind == "nearest" else "linear", dx, dy):
                near |= _neighbours(quality[here], left, below, ncols, nlines, di, dj)
            out_quality[there] = near
        g = iraffmt.g
        said.append(
            f" {names[0]}[{f.c1}:{f.c2},{f.l1}:{f.l2}]  [{left + 1}:{left + ncols},"
            f"{below + 1}:{below + nlines}]  {g(float(f.dx))}  {g(float(f.dy))}  "
            f"{names[1]}[{c1}:{c1 + ncols - 1},{l1}:{l1 + nlines - 1}]  "
            f"{'INDEF' if add is None else g(float(add))}")
    return Aligned(out, out_var, out_quality, said, missing)
