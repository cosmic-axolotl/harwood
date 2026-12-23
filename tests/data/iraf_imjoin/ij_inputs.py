"""The images of imjoin's and im3dtran's gabarito: python ij_inputs.py <folder>
(harwood's venv)."""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits


def _wcs(header, naxis: int, tilted: bool = False) -> None:
    for i in range(1, naxis + 1):
        header[f"CTYPE{i}"] = "LINEAR"
        header[f"CRVAL{i}"], header[f"CRPIX{i}"] = 100.0 * i, 0.5 + i
        for j in range(1, naxis + 1):
            if i == j or tilted:
                header[f"CD{i}_{j}"] = 1.5 * i if i == j else 0.01 * (3 * i + j)


def write(where: Path) -> None:
    where.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12)

    def put(name, shape, dtype, wcs=True, tilted=False, top=1000, extra=None):
        data = (rng.normal(300, 90, shape) if np.dtype(dtype).kind == "f" else
                rng.integers(0, top, shape)).astype(dtype)
        hdu = fits.PrimaryHDU(data)
        hdu.header["OBJECT"] = f"image {name}"
        if wcs:
            _wcs(hdu.header, len(shape), tilted)
        hdu.header.update(extra or {})
        hdu.writeto(where / f"{name}.fits", overwrite=True)

    put("s1", (12,), np.int16)
    put("s2", (7,), np.int16)
    put("r1", (5,), np.float32)
    put("d1", (5,), np.float64)
    put("i1", (5,), np.int32, top=2**30)
    put("u1", (5,), np.uint16, top=65000)
    put("a", (6, 8), np.float32)
    put("b", (6, 5), np.float32)
    put("c", (4, 8), np.float32)
    put("ai", (6, 8), np.int32, top=2**30)
    put("au", (6, 8), np.uint16, top=65000)
    put("as", (6, 8), np.int16)
    put("cube1", (3, 4, 5), np.float32)
    put("cube2", (2, 4, 5), np.int16)
    put("cube3", (3, 4, 2), np.float32)
    put("nowcs", (3, 4, 5), np.float64, wcs=False)
    put("tilt", (3, 4, 5), np.float32, tilted=True)
    put("ushort", (3, 4, 5), np.uint16, top=65000)
    put("wide", (3, 4, 5), np.int32, top=2**30)
    put("ltm", (3, 4, 5), np.float32, tilted=True, extra={
        "LTV1": -3.0, "LTV2": 2.0, "LTV3": 0.5, "LTM1_1": 0.5, "LTM2_2": 1.0,
        "LTM3_3": 0.25})
    put("sky", (3, 4, 5), np.float32, extra={
        "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CTYPE3": "WAVE", "CRVAL1": 150.0,
        "CRVAL2": 20.0, "CRVAL3": 5000.0, "CD1_1": -1e-4, "CD2_2": 1e-4, "CD3_3": 2.0,
        "WCSDIM": 3, "WAT0_001": "system=image",
        "WAT1_001": "wtype=tan axtype=ra", "WAT2_001": "wtype=tan axtype=dec",
        "WAT3_001": "wtype=linear label=Wavelength units=angstroms"})
    put("attr", (3, 4, 5), np.float32, extra={
        "WCSDIM": 3, "WAT0_001": "system=world",
        "WAT1_001": "wtype=linear label=Position units=arcsec format=%6.1f",
        "WAT2_001": "wtype=linear",
        "WAT3_001": "wtype=linear label=Wavelength units=angstroms"})


if __name__ == "__main__":
    write(Path(sys.argv[1]))
