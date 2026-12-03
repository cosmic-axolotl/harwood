"""The spectra of rvidlines' gabarito: python rvid_inputs.py <folder> (harwood's venv).

A galaxy's emission lines at 780 km/s (Halpha, [N II], [S II]) in a 1-D spectrum
with a header rvidlines' heliocentric correction can read (DATE-OBS, UT, RA, DEC,
EPOCH), the same without DATE-OBS, a G star's absorption lines (Hbeta, Mg b, Fe)
at -150 km/s, Halpha and [N II] broad enough to blend, a two-aperture multispec
(780 and 1500 km/s), a long slit whose velocity changes along it, and the line
list, with its labels."""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

C = 299792.5
EMISSION = {6548.06: 0.8, 6562.82: 4.5, 6583.57: 2.4, 6716.44: 0.9, 6730.82: 0.7}
ABSORPTION = {4861.33: 0.45, 4957.6: 0.12, 5167.32: 0.3, 5172.68: 0.35, 5183.60: 0.4,
              5269.54: 0.25, 5328.0: 0.15}
LINES = """# rest wavelengths, with their names
4861.33 H-beta
4957.6  Fe I
5167.32 Mg b1
5172.68 Mg b2
5183.60 Mg b3
5269.54 Fe I
5328.0  Fe I
6548.06 [NII]
6562.82 H-alpha
6583.57 [NII]
6716.44 [SII]
6730.82 [SII]
"""
HEAD = {"DATE-OBS": "1992-06-12", "UT": "04:30:00", "RA": "17:17:07.3",
        "DEC": "43:08:11", "EPOCH": 2000.0}


def emit(w, z, width, cont=100.0, scale=1.0):
    f = cont * (1.0 + 0.05 * (w - w[0]) / (w[-1] - w[0]))
    for rest, amp in EMISSION.items():
        f = f + scale * amp * 100.0 * np.exp(-0.5 * ((w - rest * (1 + z)) / width) ** 2)
    return f


def absorb(w, z, width):
    f = 1000.0 * (1.0 + 0.1 * (w - 5000.0) / 1000.0)
    for rest, depth in ABSORPTION.items():
        f = f * (1.0 - depth * np.exp(-0.5 * ((w - rest * (1 + z)) / width) ** 2))
    return f


def linear(where, name, w0, dw, data, **cards):
    h = fits.Header()
    h.update({"OBJECT": name, "CRVAL1": w0, "CRPIX1": 1.0, "CDELT1": dw, "CD1_1": dw,
              "CTYPE1": "LINEAR", "WCSDIM": 1, "DC-FLAG": 0,
              "WAT0_001": "system=equispec",
              "WAT1_001": "wtype=linear label=Wavelength units=angstroms",
              "APNUM1": "1 1 100.00 110.00"})
    h.update(cards)
    fits.writeto(where / f"{name}.fits", np.asarray(data, np.float32), h, overwrite=True)


def write(where: Path) -> None:
    where.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    w = 6300.0 + 1.1 * np.arange(800)
    galaxy = emit(w, 780.0 / C, 2.2) + rng.normal(0, 1.5, w.size)
    linear(where, "galaxy", 6300.0, 1.1, galaxy, **HEAD)
    linear(where, "nohead", 6300.0, 1.1, galaxy)
    ws = 4800.0 + 0.8 * np.arange(700)
    star = absorb(ws, -150.0 / C, 1.4) + rng.normal(0, 2.0, ws.size)
    linear(where, "star", 4800.0, 0.8, star, **HEAD)
    blend = emit(w, 780.0 / C, 7.0) + rng.normal(0, 1.0, w.size)
    linear(where, "blend", 6300.0, 1.1, blend)
    # two apertures, 780 and 1500 km/s
    two = np.vstack([emit(w, v / C, 2.2) + rng.normal(0, 1.5, w.size)
                     for v in (780.0, 1500.0)]).astype(np.float32)
    h = fits.Header()
    h.update({"OBJECT": "pair", "WCSDIM": 2, "CTYPE1": "MULTISPE", "CTYPE2": "MULTISPE",
              "CD1_1": 1.0, "CD2_2": 1.0, "LTM1_1": 1.0, "LTM2_2": 1.0,
              "WAT0_001": "system=multispec",
              "WAT1_001": "wtype=multispec label=Wavelength units=angstroms",
              "APID1": "east", "APID2": "west", **HEAD})
    wat = ('wtype=multispec spec1 = "3 1 0 6300. 1.1 800 0. 10. 20." '
           'spec2 = "5 1 0 6300. 1.1 800 0. 30. 40."')
    for k in range(0, len(wat), 68):           # IRAF's own way: 68 characters a card
        h[f"WAT2_{k // 68 + 1:03d}"] = wat[k:k + 68]
    fits.writeto(where / "pair.fits", two, h, overwrite=True)
    # a long slit: 15 lines, the velocity from 600 to 960 km/s along it
    slit = np.vstack([emit(w, (600.0 + 24.0 * j) / C, 2.2, scale=0.4 + 0.04 * j)
                      + rng.normal(0, 1.0, w.size) for j in range(15)]).astype(np.float32)
    h = fits.Header()
    h.update({"OBJECT": "slit", "WCSDIM": 2, "CTYPE1": "LINEAR", "CTYPE2": "LINEAR",
              "CRVAL1": 6300.0, "CRPIX1": 1.0, "CDELT1": 1.1, "CD1_1": 1.1,
              "CRVAL2": 1.0, "CRPIX2": 1.0, "CDELT2": 1.0, "CD2_2": 1.0,
              "LTM1_1": 1.0, "LTM2_2": 1.0, "DISPAXIS": 1, "DC-FLAG": 0,
              "WAT0_001": "system=world",
              "WAT1_001": "wtype=linear label=Wavelength units=angstroms",
              "WAT2_001": "wtype=linear", **HEAD})
    fits.writeto(where / "slit.fits", slit, h, overwrite=True)
    (where / "lines.dat").write_text(LINES, encoding="utf-8")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
