"""The dispersion of the spectra in an image, an aperture at a time, for mk1dspec.

What IRAF's smw interface does for it (noao/onedspec/smw: smw_openim, smw_gwattrs,
smw_swattrs, smw_saveim): an image whose spectra share a dispersion is EQUISPEC, the
apertures in APNUMn; once one of them differs it is MULTISPEC, a specN for each; and it
goes back to EQUISPEC when they are the same again.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from . import iraffmt, shdr

#: What a spectrum's coordinates are written in.
_CARDS = ("WCSDIM", "WAXMAP", "CTYPE", "CRVAL", "CRPIX", "CDELT", "CD1_", "CD2_", "CD3_",
          "LTM", "LTV", "WAT", "APNUM", "DC-FLAG", "NP2")


@dataclass(frozen=True)
class Row:
    """A spectrum: w1 and dw in wavelength; dtype -1 pixels, 0 linear, 1 log, 2 a function."""

    ap: int
    beam: int
    dtype: int = -1
    w1: float = 1.0
    dw: float = 1.0
    nw: int = 0
    z: float = 0.0
    low: float | None = None
    high: float | None = None
    coeff: str = ""


def new(ncols: int, nlines: int) -> list[Row]:
    """The spectra of a new image, in pixels."""
    return [Row(i, i, nw=ncols) for i in range(1, nlines + 1)]


def read(header, shape: tuple) -> tuple[shdr.Smw, list[Row]]:
    """The spectra of an image, its axes' lengths the first first."""
    smw = shdr.open_smw(header, shape)
    rows = []
    for i in range(1, smw.nspec + 1):
        ap, beam, dtype, w1, dw, nw, z, low, high, coeff = shdr.gwattrs(smw, i)
        limits = [low[0], high[0]]
        if smw.format == shdr.MS:
            words = smw.specs[shdr._physical_line(smw, i)].text.split()[7:9]
            limits = [None if word.startswith("INDEF") else v
                      for word, v in zip(words, limits, strict=False)]
        rows.append(Row(ap, beam, -1 if dtype is None else dtype, w1, dw, nw, z, *limits,
                        coeff))
    return smw, rows


def _g14(value: float) -> str:
    return iraffmt.printf(float(value), "g", 14, double=True)


def _f2(value: float | None) -> str:
    return "INDEF" if value is None else iraffmt.printf(float(value), "f", 2)


def _logs(row: Row) -> tuple[float, float]:
    """The start and step as they are written."""
    if row.dtype != shdr.DCLOG:
        return row.w1, row.dw
    end = row.w1 + (row.nw - 1) * row.dw
    return math.log10(row.w1), math.log10(end / row.w1) / (row.nw - 1)


def _alike(rows: list[Row]) -> bool:
    first, same = rows[0], shdr.iraffmt_fp_equal
    return all(r.dtype <= 1 and r.dtype == first.dtype and r.nw == first.nw
               and same(r.w1, first.w1) and same(r.dw, first.dw) and same(r.z, first.z)
               for r in rows)


def write(header, rows: list[Row], ncols: int, ndim: int, multispec: bool = False,
          labelled: bool = True, lterm: tuple[float, float] = (1.0, 0.0)) -> None:
    """The coordinates into the header. `labelled`: the axis is in Angstroms; `lterm`: the
    scale and offset of the image's columns in the original's."""
    for key in [k for k in header if k.startswith(_CARDS)]:
        header.remove(key, ignore_missing=True)
    label = " label=Wavelength units=Angstroms" if labelled else ""
    scale, offset = lterm
    if multispec or not _alike(rows):
        texts = []
        for k, row in enumerate(rows, 1):
            w1, dw = _logs(row)
            tail = f" {row.coeff}" if row.coeff else ""
            texts.append(f'spec{k} = "{row.ap} {row.beam} {row.dtype} {_g14(w1)} {_g14(dw)} '
                         f'{row.nw} {_g14(row.z)} {_f2(row.low)} {_f2(row.high)}{tail}"')
        _linear(header, 2, "MULTISPE", 0.0, 1.0, scale, offset)
        _text(header, 0, "system=multispec")
        _text(header, 1, "wtype=multispec" + label)
        _text(header, 2, "wtype=multispec " + " ".join(texts))
        return
    for k, row in enumerate(rows, 1):
        limits = "" if row.low is None and row.high is None \
            else f" {_f2(row.low)} {_f2(row.high)}"
        header[f"APNUM{k}" if k < 1000 else f"AP{k}"] = f"{row.ap} {row.beam}{limits}"
    row = rows[0]
    if row.dtype != -1:
        header["DC-FLAG"] = row.dtype
    if row.nw < ncols:
        header["NP2"] = row.nw
    w1, dw = _logs(replace(row, w1=row.w1 / (1 + row.z), dw=row.dw / (1 + row.z)))
    _linear(header, ndim, "LINEAR", w1, dw, scale, offset)
    _text(header, 0, "system=equispec")
    _text(header, 1, "wtype=linear" + label)
    for axis in range(2, ndim + 1):
        _text(header, axis, "wtype=linear")


def _linear(header, ndim, ctype, w1, dw, scale, offset) -> None:
    header["WCSDIM"] = ndim
    for axis in range(1, ndim + 1):
        header[f"CTYPE{axis}"] = ctype
    if ctype == "LINEAR":
        header["CRVAL1"], header["CRPIX1"] = float(w1), float(scale + offset)
    for name in ("CDELT{0}", "CD{0}_{0}", "LTM{0}_{0}"):
        for axis in range(1, ndim + 1):
            first = scale if name[0] == "L" else dw / scale
            header[name.format(axis)] = float(first) if axis == 1 else 1.0
    if offset:
        header["LTV1"] = float(offset)


def _text(header, axis: int, text: str) -> None:
    for k in range(0, len(text), 68):
        number = k // 68 + 1
        key = f"WAT{axis}_{number:03d}" if number < 1000 else f"WAT{axis}{number:04d}"
        header[key] = text[k:k + 68]


def lterm(smw: shdr.Smw) -> tuple[float, float]:
    matrix, vector = smw.lterm
    return float(np.asarray(matrix)[0, 0]), float(np.asarray(vector)[0])
