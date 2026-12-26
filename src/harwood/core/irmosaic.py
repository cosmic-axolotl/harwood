"""IRAF's nproto.irmosaic, noao/nproto/ir/t_irmosaic.x: frames laid side by side on a grid,
and the database that iralign, irmatch1d and irmatch2d read.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.

Not IRAF's: with nimrows larger than the grid needs, IRAF leaves the last line of the output
unwritten (zeros); here it has the border's value, like the others.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import iraffmt

CORNERS = ("ll", "lr", "ul", "ur")
f32 = np.float32


def indices(num: int, nx: int, ny: int, corner: str, column: bool,
            raster: bool) -> tuple[int, int]:
    """ir_indices: the (column, row) of the grid, from 1, of the num-th frame."""
    along, across = (ny, nx) if column else (nx, ny)
    strip, place = (num - 1) // along + 1, (num - 1) % along + 1
    from_far_strip = corner[1] == "r" if column else corner[0] == "u"
    from_far_end = corner[0] == "u" if column else corner[1] == "r"
    where = across - strip + 1 if from_far_strip else strip
    # From the far side it is the strip's own number that says which ones go back, not its
    # turn: with an even number of strips the first one already does.
    back = raster and where % 2 == (1 if from_far_strip else 0)
    if from_far_end != back:
        place = along - place + 1
    return (where, place) if column else (place, where)


def _order(data: list[int]) -> list[int]:
    """ir_qsorti: the indices that sort `data`; with frames that overlap, the order it leaves
    equal ones in says which goes on top."""
    b = list(range(len(data)))
    stack = [(0, len(data) - 1)]
    while stack:
        low, high = stack.pop()
        if low >= high:
            continue
        i, j, pivot = low - 1, high, data[b[high]]
        while i < j:
            i += 1
            while data[b[i]] < pivot:
                i += 1
            j -= 1
            while j > i and data[b[j]] > pivot:
                j -= 1
            if i < j:
                b[i], b[j] = b[j], b[i]
        b[i], b[high] = b[high], b[i]
        stack += [(low, i - 1), (i + 1, high)]
    return b


@dataclass
class Layout:
    """Where each frame of a grid goes, in pixels from 1, and the size of the whole."""

    nx: int
    ny: int
    ncols: int
    nrows: int
    xoverlap: int
    yoverlap: int
    corner: str
    column: bool
    raster: bool
    shape: tuple[int, int]
    boxes: list[tuple[int, int, int, int]]      # c1, c2, l1, l2


def layout(nx: int, ny: int, ncols: int, nrows: int, corner: str = "ll",
           column: bool = False, raster: bool = False, xoverlap: int = -1,
           yoverlap: int = -1, nimcols: int | None = None,
           nimrows: int | None = None) -> Layout:
    """ir_setim and ir_setup."""
    width = max(nimcols or 0, nx * ncols - (nx - 1) * xoverlap)
    height = max(nimrows or 0, ny * nrows - (ny - 1) * yoverlap)
    boxes = []
    for num in range(1, nx * ny + 1):
        i, j = indices(num, nx, ny, corner, column, raster)
        c1, l1 = 1 + (i - 1) * (ncols - xoverlap), 1 + (j - 1) * (nrows - yoverlap)
        boxes.append((c1, c1 + ncols - 1, l1, l1 + nrows - 1))
    return Layout(nx, ny, ncols, nrows, xoverlap, yoverlap, corner, column, raster,
                  (height, width), boxes)


def mosaic(grid: Layout, frames: list, border, dtype=f32) -> np.ndarray:
    """ir_mkmosaic: the frames (None: missing) on their places, `border` elsewhere. Where
    rows of frames overlap, the upper one is on top, its own gaps included."""
    out = np.full(grid.shape, border, dtype)
    order = _order([box[2] for box in grid.boxes])
    for start in range(0, len(order), grid.nx):
        row = order[start:start + grid.nx]
        _, _, l1, l2 = grid.boxes[row[0]]
        lines = out[l1 - 1:l2]
        lines[:] = border
        for k in row:
            if frames[k] is not None:
                lines[:, grid.boxes[k][0] - 1:grid.boxes[k][1]] = frames[k]
    return out


def median(pixels) -> np.float32:
    """amedr: the middle pixel, the lower one of two."""
    flat = np.asarray(pixels, f32).ravel()
    middle = (flat.size + 1) // 2 - 1
    return np.partition(flat, middle)[middle]


def _places(grid: Layout, names: list[str], output: str, medians: list,
            subtract: bool) -> list[str]:
    """A line for each frame: its name, where it went, its median and what was added."""
    out = []
    for name, (c1, c2, l1, l2), level in zip(names, grid.boxes, medians, strict=True):
        said = "INDEF" if level is None else iraffmt.g(float(level))
        added = iraffmt.g(-float(level) if subtract else 0.0)
        out.append(f"{name}  {output}[{c1}:{c2},{l1}:{l2}]  {said}  {added}")
    return out


def record(grid: Layout, names: list[str], output: str, medians: list, subtract: bool,
           trim: str, section: str, oval: float) -> tuple[list[str], list[str]]:
    """ir_dtwparams and ir_dtwinput: the database's lines, and what verbose prints."""
    places = _places(grid, names, output, medians, subtract)
    lines = [f"# {iraffmt.cnvtime()}", f"begin\t{output}", f"\ttrimsection\t{trim}",
             f"\tmedsection\t\t{section}", f"\tncols\t\t{grid.ncols}",
             f"\tnrows\t\t{grid.nrows}", f"\tnxsub\t\t{grid.nx}", f"\tnysub\t\t{grid.ny}",
             f"\tnxoverlap\t{grid.xoverlap}", f"\tnyoverlap\t{grid.yoverlap}",
             f"\tcorner\t\t{grid.corner}",
             f"\torder\t\t{'column' if grid.column else 'row'}",
             f"\traster\t\t{'yes' if grid.raster else 'no'}",
             f"\toval\t\t{iraffmt.g(float(f32(oval)))}", f"\tnsubrasters\t{len(places)}",
             *[f"\t{place}" for place in places]]
    return lines, [f"imcopy  {place}" for place in places]
